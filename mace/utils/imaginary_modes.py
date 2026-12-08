"""Imaginary vibrational modes of a FREQ output: one rule for the GUI's run
analysis (mace/gui/runinfo.py) and the property extractor's
``num_imaginary_frequencies``."""
from typing import Any, Dict, List, Optional, Sequence, Tuple

NOISE_CM = 20.0


def is_molecule(text: str) -> bool:
    """The output is of a molecule: dimensionality 0 as the one reader reads it
    (mace/codes/crystal/dimensionality.py)."""
    from mace.codes.crystal.dimensionality import from_text
    return from_text(text)[0] == 0


def is_linear(points: Sequence[Tuple[float, float, float]]) -> bool:
    """The atoms (Cartesian) lie on a line: 2 atoms, or the second singular
    value of the centered coordinates is negligible."""
    pts = list(points)
    if len(pts) <= 2:
        return len(pts) == 2
    try:
        import numpy as np
        a = np.asarray(pts, float)
        a = a - a.mean(axis=0)
        s = np.linalg.svd(a, compute_uv=False)
        return bool(s[1] < 1e-3 * max(s[0], 1e-12))
    except Exception:
        return False


def vibrations(freqs: List[float], molecule: bool, linear: bool, polymer: bool = False) -> List[float]:
    """The modes left after dropping the expected zero (rigid-body) modes:
    the 3 closest to zero for a crystal or slab, 6 for a molecule, 5 for a
    linear one, 4 for a ``polymer`` (three translations and the turn about
    its axis; 3 when every atom lies on the axis, ``linear``). ``freqs`` has
    one entry per mode (degenerate rows expanded); the result keeps their
    order."""
    if molecule:
        drop = 5 if linear else 6
    else:
        drop = (3 if linear else 4) if polymer else 3
    order = sorted(range(len(freqs)), key=lambda i: abs(freqs[i]))
    keep = set(order[drop:])
    return [f for i, f in enumerate(freqs) if i in keep]


def imaginary(freqs: List[float], molecule: bool, linear: bool,
              noise_cm: float = NOISE_CM, polymer: bool = False) -> Optional[Dict[str, Any]]:
    """{severity, n, lowest} for the negative modes left after dropping the
    expected zero modes (vibrations: 3 for a crystal or slab, 4 or 3 for a
    polymer, 6 for a molecule, 5 for a linear one), or None. ``freqs`` has one entry per mode (degenerate rows
    expanded). Below ``noise_cm`` in size: info (usually numerical noise),
    else a warning, whose ``n`` counts only the modes beyond the noise."""
    if not freqs:
        return None
    neg = sorted(f for f in vibrations(freqs, molecule, linear, polymer) if f < 0)
    if not neg:
        return None
    lowest = neg[0]
    real = [f for f in neg if abs(f) >= noise_cm]
    if real:
        return {"severity": "warning", "n": len(real), "lowest": lowest}
    return {"severity": "info", "n": len(neg), "lowest": lowest}


def count_imaginary(freqs: List[float], molecule: bool, linear: bool,
                    noise_cm: float = NOISE_CM, polymer: bool = False) -> int:
    """The number of imaginary modes beyond the noise (0 for none or noise only)."""
    im = imaginary(freqs, molecule, linear, noise_cm, polymer)
    return im["n"] if im and im["severity"] == "warning" else 0


MISSING_VIBRATIONS = ("{zero} modes at zero frequency and {found} vibrations for {atoms} atoms; a {kind} has "
                      "{rigid} and {expected}: {missing} vibration{s} missing from CRYSTAL's list. Run the "
                      "frequency deck again without symmetry (`low_dim_symmetry: NONE`) or with another STEPSIZE")
#: a chain's Γ list with fewer zero modes than its rigid-body motions: one of them was given a frequency
MISSING_ZERO_MODES = ("{zero} modes at zero frequency for {atoms} atoms; a {kind} has {rigid} (three translations{turn}): "
                      "{missing} of them {verb} a frequency, so CRYSTAL's list is wrong. Run the frequency deck in "
                      "rod group 1 (`low_dim_symmetry: NONE`)")


def molecule_atoms(text: str) -> List[Tuple[float, float, float]]:
    """The Cartesian positions (Å) of every atom of a molecule's output: the last table "ATOMS IN THE
    ASYMMETRIC UNIT n - ATOMS IN THE UNIT CELL: N" (rows "1 T 7 N x y z"); empty when there is none. For a
    chain's output the same table, x a fraction of the cell."""
    import re
    at = text.rfind("ATOMS IN THE ASYMMETRIC UNIT")
    if at < 0:
        return []
    head = re.match(r"ATOMS IN THE ASYMMETRIC UNIT\s+\d+ - ATOMS IN THE UNIT CELL:\s+(\d+)", text[at:])
    rows = re.findall(r"^\s+\d+\s+[TF]\s+\d+\s+\S+\s+(-?\d\.\d+E[+-]\d+)\s+(-?\d\.\d+E[+-]\d+)\s+(-?\d\.\d+E[+-]\d+)\s*$",
                      text[at:at + 400 + 100 * (int(head.group(1)) if head else 0)], re.M)
    if not head or len(rows) < int(head.group(1)):
        return []
    return [(float(x), float(y), float(z)) for x, y, z in rows[:int(head.group(1))]]


def _on_axis(atoms: List[Tuple[float, float, float]]) -> bool:
    """Every atom of a chain's table (x a fraction of the cell, y and z in Å) lies on its axis."""
    return max(abs(y) for _x, y, _z in atoms) < 1e-6 and max(abs(z) for _x, _y, z in atoms) < 1e-6


def chain_on_axis(text: str) -> bool:
    """A chain's output (its last atom table) has every atom on its axis: 3 rigid-body modes, not 4."""
    atoms = molecule_atoms(text)
    return bool(atoms) and _on_axis(atoms)


def missing_vibrations_in(text: str, freqs: List[float]) -> Optional[Dict[str, Any]]:
    """``missing_vibrations`` for a CRYSTAL output's text and its mode list (None unless it is a molecule's or a
    chain's)."""
    if not freqs:
        return None
    from mace.codes.crystal.dimensionality import from_text
    dim = from_text(text)[0]
    if dim not in (0, 1):
        return None
    atoms = molecule_atoms(text)
    if not atoms:
        return None
    if dim == 1:
        # a chain whose atoms all lie on its axis has no turn about it: 3 rigid-body modes, not 4
        return missing_vibrations(freqs, len(atoms), False, _on_axis(atoms), chain=True)
    return missing_vibrations(freqs, len(atoms), True, is_linear(atoms))


def missing_vibrations(freqs: List[float], atoms: int, molecule: bool, linear: bool,
                       chain: bool = False) -> Optional[Dict[str, Any]]:
    """{missing, zero, found, expected, message} when a molecule's complete mode list (3N modes, one entry per
    mode) has more modes at exactly zero than its 6 (linear: 5) rigid-body motions, so fewer vibrations than
    3N − 6 (3N − 5); for a ``chain`` (N atoms per cell, the modes at Γ) other than its 4 (three translations and
    the turn about its axis; a ``linear`` chain, every atom on the axis, has 3): more is a vibration missing,
    fewer a rigid-body motion given a frequency (``missing`` counts either). Else None. CRYSTAL prints those
    modes as 0.0000 and no vibration so; one run of a molecule in a point group with central differences lost
    a vibration this way (tests/data/lowdim_groups/freq/), and chains in rod groups 30 and 21 got 3
    (tests/data/lowdim_groups/freq_chains/). A fragment's list (fewer than 3N modes) and a crystal or slab are
    not judged."""
    if not (molecule or chain) or atoms < 2 or len(freqs) != 3 * atoms:
        return None
    rigid = (3 if linear else 4) if chain else (5 if linear else 6)
    zero = sum(1 for f in freqs if f == 0.0)
    if chain and zero < rigid:
        missing = rigid - zero
        return {"missing": missing, "zero": zero, "found": len(freqs) - zero, "expected": 3 * atoms - rigid,
                "message": MISSING_ZERO_MODES.format(zero=zero, atoms=atoms, rigid=rigid,
                                                     kind="linear chain" if linear else "chain",
                                                     turn="" if linear else " and the turn about its axis",
                                                     missing=missing, verb="was given" if missing == 1 else
                                                     "were given")}
    if zero <= rigid:
        return None
    missing = zero - rigid
    found, expected = len(freqs) - zero, 3 * atoms - rigid
    return {"missing": missing, "zero": zero, "found": found, "expected": expected,
            "message": MISSING_VIBRATIONS.format(zero=zero, found=found, atoms=atoms, rigid=rigid, expected=expected,
                                                 kind=("linear chain" if linear else "chain") if chain else
                                                 ("linear molecule" if linear else "molecule"), missing=missing,
                                                 s=" is" if missing == 1 else "s are")}
