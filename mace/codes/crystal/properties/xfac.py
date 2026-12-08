"""The X-ray structure factors of an XFAC run (CRYSTAL23 manual pp. 357-358) and CRYSTAL's XRD table
(XRDSPEC, p. 360), read from the properties output: the one reader of the extractor, ``mace analyze
pxrd`` and the GUI's PXRD tab.

What CRYSTAL23 prints (measured on HPCC, diamond, hBN, polyacetylene, EC, spin-polarized and closed-shell
parents, 2026-11-18)::

     H K L INDICES REFER TO THE CONVENTIONAL LATTICE        (or THE PRIMITIVE LATTICE, PC 0)
     *                   X-RAY STATIC STRUCTURE FACTORS                     *
     NUMBER OF FACTORS COMPUTED :   20
        ALPHA+BETA ELECTRONS
      H  K  L   PX     PY     PZ    REAL PART   IMAG. PART    Fhkl   Multipl.
      0  0  0  0.000  0.000  0.000  0.1200E+02  0.0000E+00  0.1200E+02   1

PX, PY, PZ: the reflection's reciprocal vector, Cartesian, bohr^-1 (diamond (1 0 0): 2 pi / a); a list
(ISS > 0) prints no Multipl. column; a spin-polarized parent prints a second table, ALPHA-BETA (the spin
density's factors). The run's cell and atoms are its header's "DIRECT LATTICE VECTOR COMPONENTS (ANGSTROM)"
and atom table (Angstrom). XRDSPEC prints its own factors (indices below NRIF), then a table
``H K L 2THETA DIST INT INT-LP INT-LP-DW`` and the spectrum.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROW = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
                  r"(-?\d\.\d+E[-+]\d+)\s+(-?\d\.\d+E[-+]\d+)\s+(-?\d\.\d+E[-+]\d+)(?:\s+(\d+))?\s*$")
_XRD = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
                  r"(-?\d+\.\d+)\s*$")
_NUM = r"(-?\d+\.\d+(?:E[-+]\d+)?)"


class XfacError(ValueError):
    """The output holds no structure factors MACE can read."""


def _table(lines: List[str], i: int) -> List[Dict[str, Any]]:
    rows = []
    for ln in lines[i:]:
        m = _ROW.match(ln)
        if m:
            g = m.groups()
            rows.append({"hkl": [int(g[0]), int(g[1]), int(g[2])], "k_bohr": [float(g[3]), float(g[4]), float(g[5])],
                         "re": float(g[6]), "im": float(g[7]), "F": float(g[8]),
                         "multiplicity": int(g[9]) if g[9] is not None else None})
        elif rows and ln.strip() and not ln.strip().startswith("H  K  L"):
            break
    return rows


def _cell_and_atoms(lines: List[str]) -> Dict[str, Any]:
    cell, atoms = None, []
    for i, ln in enumerate(lines):
        if "DIRECT LATTICE VECTOR COMPONENTS (ANGSTROM)" in ln and cell is None:
            cell = [[float(x) for x in lines[i + k].split()[:3]] for k in (1, 2, 3)]
        if re.match(r"^\s*ATOM\s+N\.AT\.\s+SHELL\s+X\(A\)", ln) and not atoms:
            for row in lines[i + 2:]:
                m = re.match(r"^\s*(\d+)\s+(\d+)\s+([A-Z][A-Za-z]?)\s+\d+\s+" + r"\s+".join([_NUM] * 3), row)
                if not m:
                    break
                atoms.append({"z": int(m.group(2)) % 100, "symbol": m.group(3).capitalize(),
                              "cart": [float(m.group(4)), float(m.group(5)), float(m.group(6))]})
    return {"cell": cell, "atoms": atoms}


def read_xfac(path=None, text: Optional[str] = None) -> Dict[str, Any]:
    """{indices ("conventional"/"primitive"), factors [{hkl, k_bohr, re, im, F, multiplicity}] (the charge
    density's, ALPHA+BETA), spin_factors (ALPHA-BETA, or None), f000, cell (Angstrom rows), atoms, xrdspec
    (None, or {wavelength, b, rows [{hkl, two_theta, d, int, int_lp, int_lp_dw}]})}."""
    if text is None:
        text = Path(path).read_text(errors="replace")
    lines = text.splitlines()
    indices = None
    blocks: List[Dict[str, Any]] = []
    xrd_from = None
    for i, ln in enumerate(lines):
        if "INDICES REFER TO THE" in ln and indices is None:
            indices = "conventional" if "CONVENTIONAL" in ln else "primitive"
        elif ln.strip() in ("ALPHA+BETA ELECTRONS", "ALPHA-BETA ELECTRONS"):
            blocks.append({"kind": "spin" if "ALPHA-BETA" in ln else "charge", "rows": _table(lines, i + 1),
                           "line": i})
        elif re.match(r"^[ \t]*T{10,}[ \t]+XFAC\b", ln) and xrd_from is None:
            xrd_from = i
    end_xfac = xrd_from if xrd_from is not None else len(lines)
    own = [b for b in blocks if b["line"] < end_xfac] or blocks
    charge = next((b["rows"] for b in own if b["kind"] == "charge"), None)
    if not charge:
        raise XfacError("the output holds no X-ray structure factors (no ALPHA+BETA ELECTRONS table)")
    spin = next((b["rows"] for b in own if b["kind"] == "spin"), None)
    f000 = next((r["F"] for r in charge if r["hkl"] == [0, 0, 0]), None)
    out: Dict[str, Any] = {"indices": indices or "conventional", "factors": charge, "spin_factors": spin,
                           "f000": f000, "xrdspec": None, **_cell_and_atoms(lines)}
    m = re.search(r"WAVELENGTH LAMBDA =\s*" + _NUM + r" ANGSTROM", text)
    if m:
        b = re.search(r"DEBYE-WALLER THERMAL FACTOR B =\s*" + _NUM, text)
        rows = []
        for ln in lines[text[:m.start()].count("\n"):]:
            x = _XRD.match(ln)
            if x:
                g = x.groups()
                rows.append({"hkl": [int(g[0]), int(g[1]), int(g[2])], "two_theta": float(g[3]), "d": float(g[4]),
                             "int": float(g[5]), "int_lp": float(g[6]), "int_lp_dw": float(g[7])})
            elif rows and "XRD SPECTRUM" in ln:
                break
        out["xrdspec"] = {"wavelength": float(m.group(1)), "b": float(b.group(1)) if b else None, "rows": rows}
    return out


def strongest(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The reflection other than (0 0 0) with the largest |F| (the first in CRYSTAL's order on a tie)."""
    rows = [r for r in data["factors"] if r["hkl"] != [0, 0, 0]]
    return max(rows, key=lambda r: r["F"]) if rows else None


def _parent_scf(out: Path) -> Optional[Path]:
    """The SCF output the XFAC run ran from: <base>_sp.out, <base>_opt.out or <base>.out (<base>: the stem without
    opt2d3's _xfac or _xfac_pato) in the run's folder or an SP/OPT folder beside it (the example suite's SP/), else
    None."""
    base = re.sub(r"_xfac(?:_pato)?\d*$", "", out.stem)
    if base == out.stem:
        return None
    dirs = [out.parent]
    try:
        # an SCF step's folder beside it: the example suite's SP/, a workflow's step_NNN_SP/ (or OPT)
        dirs += sorted(d for d in out.parent.parent.iterdir() if d.is_dir() and d != out.parent
                       and re.search(r"(^|_)(SP|OPT)$", d.name, re.I))[:200]
    except OSError:
        pass
    for name in (f"{base}_sp.out", f"{base}_opt.out", f"{base}.out"):
        for d in dirs:
            if (d / name).is_file():
                return d / name
    return None


def run_structure(out, data: Dict[str, Any]) -> Dict[str, Any]:
    """{cell, atoms} of the XFAC run: the header's cell (CRYSTAL's Cartesian frame, the frame of the factors'
    reciprocal vectors) with the fractional positions of its parent SCF output's final geometry when one is found
    whose atoms are the run's (to 0.002 in fractional coordinates: the header prints 3 decimals of Angstrom),
    else the header's own. The header's 3-decimal positions break the exact cancellations of a structure
    (diamond's (2 2 2) and (2 0 0))."""
    import numpy as np
    cell, atoms = data.get("cell"), data.get("atoms") or []
    parent = _parent_scf(Path(out)) if out is not None else None
    if parent is not None and cell and atoms:
        try:
            from mace.analysis.structure import load
            st = load(parent, -1)
            C = np.asarray(cell, float)
            head = np.asarray([a["cart"] for a in atoms], float) @ np.linalg.inv(C)
            frac = np.asarray(st.frac, float)
            lengths_ok = np.allclose(np.linalg.norm(st.cell, axis=1), np.linalg.norm(C, axis=1), atol=2e-3)
            if lengths_ok and len(frac) == len(head) and \
                    all(int(st.numbers[i]) == a["z"] for i, a in enumerate(atoms)):
                shift = np.round(head - frac)
                if np.abs(frac + shift - head).max() < 2e-3:
                    cart = (frac + shift) @ C
                    return {"cell": C.tolist(), "atoms": [{"z": a["z"], "symbol": a["symbol"], "cart": cart[i].tolist()}
                                                          for i, a in enumerate(atoms)], "from": parent.name}
        except Exception:  # boundary: a parent that cannot be read leaves the header's geometry
            pass
    return {"cell": cell, "atoms": atoms, "from": None}


def structure_and_factors(out, db=None):
    """(Structure, factors) of an XFAC run for the powder pattern (mace.analysis.pxrd.reflections' ``factors``):
    the run's cell and atoms from its .out (its header), and the charge density's computed factors; from the
    arrays materials.db stored (``db``, else the nearest) when the file is gone. ValueError when neither has
    them, or for a cell that is not 3D (a powder pattern needs a crystal)."""
    import numpy as np
    from mace.analysis.structure import Structure
    out = Path(out)
    if out.is_file():
        data = read_xfac(out)
        data.update({k: v for k, v in run_structure(out, data).items() if k != "from"})
    else:
        from mace.database import arrays as A
        data = A.stored_xfac(out, db)
        if data is None:
            raise XfacError(f"{out.name} is not here and no database stores its structure factors")
        data.update(data.pop("geometry", {}))
    if not data.get("cell") or not data.get("atoms"):
        raise XfacError(f"{out.name} prints no cell and atoms to place the reflections in")
    cell = np.asarray(data["cell"], float)
    cart = np.asarray([a["cart"] for a in data["atoms"]], float)
    # the run's periodicity: CRYSTAL sets a non-periodic lattice vector formally to 500 A and lists the periodic
    # ones first (the one rule, mace.codes.crystal.dimensionality.from_lengths; None: three periodic lengths)
    from mace.codes.crystal.dimensionality import from_lengths
    dim = from_lengths(np.linalg.norm(cell, axis=1))
    pbc = (True, True, True) if dim is None else tuple(i < dim for i in range(3))
    st = Structure(cell, cart @ np.linalg.inv(cell), [a["z"] for a in data["atoms"]], pbc, name=out.stem)
    st.require_3d("Powder diffraction")
    factors = {"k_bohr": [r["k_bohr"] for r in data["factors"]], "F": [r["F"] for r in data["factors"]],
               "indices": data["indices"]}
    return st, factors
