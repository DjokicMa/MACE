"""Structure helpers the pre-optimizer shares with the GUI (moved from ``mace.gui.structures`` in MACE 1.1.7).

``d12_atoms`` (a deck's structure as ase Atoms) with the helpers it uses, and ``_covalent`` (covalent radii,
complete to Og). ``mace.gui.structures`` re-exports every name here, so the old imports keep working. ase is
imported inside the functions: importing this module needs only numpy.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def cellpar_to_cell(params: Dict[str, float]) -> np.ndarray:
    from ase.geometry import cellpar_to_cell as _c
    return np.asarray(_c([params["a"], params["b"], params["c"],
                          params["alpha"], params["beta"], params["gamma"]]))


_TWO_ORIGINS = frozenset({48, 50, 59, 68, 70, 85, 86, 88, 125, 126, 129, 130, 133, 134,
                          137, 138, 141, 142, 201, 203, 222, 224, 227, 228})


_RHOMBOHEDRAL = frozenset({146, 148, 155, 160, 161, 166, 167})


def _deck_spacegroup(path: Path, parsed: Dict[str, Any]) -> int:
    """The deck's space group number; IFLAG = 1 decks give a symbol instead,
    which the parser leaves as None in ``spacegroup``."""
    if parsed.get("spacegroup") is not None:
        return int(parsed["spacegroup"])
    from mace.codes.crystal.d12.d12_constants import spacegroup_number_from_symbol
    lines = Path(path).read_text(errors="replace").splitlines()
    for i, line in enumerate(lines[1:], 1):
        if line.strip() == "CRYSTAL" and i + 2 < len(lines):
            number = spacegroup_number_from_symbol(lines[i + 2].split("#", 1)[0].strip())
            if number:
                return number
            break
    raise ValueError(f"cannot read the geometry of {Path(path).name}: "
                     "its space group record is not a number or a symbol CRYSTAL reads")


def external_keyword(path: Path) -> Optional[str]:
    """EXTERNAL / DLVINPUT when the deck reads its geometry from fort.34."""
    from mace.submission.external_geometry import deck_keyword
    return deck_keyword(path)


def _missing_external_message(path: Path) -> str:
    from mace.submission.external_geometry import missing_fort34_message
    msg = missing_fort34_message(path)
    if msg is None:     # the staged file is there; d12_atoms still reads only inline geometry
        return (f"{Path(path).name} reads its geometry from an external file "
                f"(fort.34); open that file to see the structure")
    return msg + " Or open the .out of its run to see the geometry CRYSTAL used."


class OpenInstead(ValueError):
    """The file cannot be drawn, but ``path`` (a file next to it, e.g. the
    .out of a SLAB deck's run) shows the same structure: the server names it
    and the GUI opens it instead."""

    def __init__(self, message: str, path: Path):
        super().__init__(message)
        self.path = Path(path)


def d12_atoms(path: Path):
    """A 3D deck's structure as ase Atoms: the asymmetric unit expanded by the
    space group with ase's ``crystal`` (which records the site of each atom in
    ``spacegroup_kinds`` and the group in ``info["spacegroup"]``).

    CRYSTAL's default origin (IFSO 0) is ITA origin choice 2 where a group
    has two; ``0 0 1`` asks for choice 1.

    IFSO > 1 adds the record IX IY IZ, "non-standard shift of the origin ...
    in fractions of the crystallographic cell lattice vectors times 24"
    (manual p.19). CRYSTAL23 applies the group's operations about the point
    -s (s = IX IY IZ / 24) of the deck's frame: an atom at x has the image
    R(x + s) + t - s, which is what TESTGEOM prints (P-1, s = 1/8 0 0: the
    inversion image of x = 0.1 is -0.35). So the atoms are expanded at x + s
    and the result moved back by s, keeping the deck's own frame.
    """
    from mace.codes.crystal.d12.d12_parsers import CrystalInputParser
    from ase.spacegroup import crystal

    keyword = external_keyword(path)
    if keyword:
        raise ValueError(_missing_external_message(path))
    parsed = CrystalInputParser(str(path)).parse()
    dim = parsed.get("dimensionality", "CRYSTAL")
    if dim != "CRYSTAL":
        low = _low_dim_deck_atoms(parsed, dim)
        if low is not None:                 # group 1 (every atom listed, 1.1.6) or a proved group, expanded
            return low, 1
        # the words fit every reader of a deck (the GUI, mace preopt, mace calc): each reads the .out
        out = Path(path).with_suffix(".out")
        group = _LOW_GROUP_WORD.get(dim, "group")
        number = parsed.get(_LOW_GROUP_KEY.get(dim, ""))
        if number in (None, ""):
            number = parsed.get("spacegroup")
        what = (f"{Path(path).name} is a {dim} deck in {group} {number}" if number not in (None, "")
                else f"{Path(path).name} is a {dim} deck whose {group} could not be read")
        why = (f"MACE reads a {dim} deck only in one of CRYSTAL's {group}s 1 to {_LOW_GROUP_TOP.get(dim)} that "
               f"it has checked against CRYSTAL, and only when its atoms and cell can be read")
        if out.is_file():
            raise OpenInstead(f"{what}: {why}. {out.name}, the output of its run, has the structure: "
                              "use that file instead", out)
        packed = out.with_name(out.name + ".xz")
        if packed.is_file():
            raise ValueError(f"{what}: {why}. Its run's output is compressed: unpack it (xz -dk {packed.name}) "
                             f"and use {out.name} instead")
        raise ValueError(f"{what}: {why}. Use the .out of its run instead (CRYSTAL prints every atom there)")
    if "cell_parameters" not in parsed or "atoms" not in parsed:
        why = parsed.get("geometry_unparsed") or "no CRYSTAL geometry block after the title"
        raise ValueError(f"cannot read the geometry of {Path(path).name}: {why}")
    cp = parsed["cell_parameters"]
    sg = _deck_spacegroup(path, parsed)
    numbers = [int(a["atomic_number"]) % 100 for a in parsed["atoms"]]
    basis = [[a["x"], a["y"], a["z"]] for a in parsed["atoms"]]
    origin = (parsed.get("origin_setting") or "0 0 0").split()
    shift = None
    if parsed.get("origin_shift") is not None:
        shift = np.asarray(parsed["origin_shift"], float) / 24.0
        basis = (np.asarray(basis, float) + shift).tolist()
    # ase's setting 2 is origin choice 2 only for the groups that have two
    # origins; for a rhombohedral group it means rhombohedral axes, and
    # CRYSTAL's default there is hexagonal (ase setting 1) unless the deck's
    # IFHR is 1 (its cell record is then a, alpha of the rhombohedral cell)
    if sg in _TWO_ORIGINS:
        settings = [1, 2] if origin[-1:] == ["1"] else [2, 1]
    elif parsed.get("rhombohedral_axes") and sg in _RHOMBOHEDRAL:
        settings = [2]
    else:
        settings = [1]
    last = None
    for setting in settings:
        try:
            atoms = crystal(numbers, basis=basis, spacegroup=sg, setting=setting,
                            cellpar=[cp["a"], cp["b"], cp["c"],
                                     cp["alpha"], cp["beta"], cp["gamma"]],
                            primitive_cell=False, onduplicates="error")
            break
        except Exception as exc:  # setting unavailable or overlapping atoms
            last = exc
    else:
        raise ValueError(f"cannot expand space group {sg}: {last}")
    if shift is not None:
        atoms.set_scaled_positions(np.mod(atoms.get_scaled_positions(wrap=False) - shift, 1.0))
    return atoms, sg


_LOW_GROUP_WORD = {"SLAB": "layer group", "POLYMER": "rod group", "MOLECULE": "point group"}
_LOW_GROUP_KEY = {"SLAB": "layer_group", "POLYMER": "rod_group", "MOLECULE": "point_group"}
#: the last number of CRYSTAL's layer, rod and point groups (mace.utils.lowdim_groups' tables)
_LOW_GROUP_TOP = {"SLAB": 80, "POLYMER": 99, "MOLECULE": 47}


def _low_dim_deck_atoms(parsed: Dict[str, Any], dim: str):
    """A SLAB / POLYMER / MOLECULE deck in group 1 (every atom listed: periodic directions
    fractional, the others Cartesian Å) as ase Atoms with its pbc. A deck in a layer, rod or point
    group whose operations were proved against CRYSTAL (mace.utils.lowdim_groups) is expanded to
    every atom first. None for any other group."""
    from ase import Atoms
    group = parsed.get(_LOW_GROUP_KEY.get(dim, ""))
    if group is None and dim != "MOLECULE":
        group = parsed.get("spacegroup")
    try:
        group = int(group)
    except (TypeError, ValueError):
        return None
    atoms = parsed.get("atoms") or []
    if not atoms:
        return None
    n = {"SLAB": 2, "POLYMER": 1, "MOLECULE": 0}[dim]
    cp = parsed.get("cell_parameters") or {}
    params = {"a": cp.get("a") or 1.0, "b": cp.get("b") or 1.0, "c": 1.0, "alpha": 90.0, "beta": 90.0,
              "gamma": cp.get("gamma") or 90.0}
    numbers = [int(a["atomic_number"]) for a in atoms]
    pos = [[float(a["x"]), float(a["y"]), float(a["z"])] for a in atoms]
    if group != 1:
        expanded = _expand_group_records(dim, group, numbers, pos, cp.get("a"), cp)
        if expanded is None:
            return None
        numbers, pos = expanded
    s = _block_structure({"params": params, "numbers": numbers, "positions": pos}, n)
    a = Atoms(numbers=s["numbers"], positions=s["cart"], cell=s["cell"], pbc=s["pbc"])
    a.info["mace_origin"] = [float(x) for x in s["origin"]]
    return a


def _expand_group_records(dim: str, group: int, numbers, pos, a, cell=None):
    """(numbers, positions) of every atom of a MOLECULE deck in point group ``group``, of the cell of a
    POLYMER deck in rod group ``group`` (x fractional, as the records) or of the cell of a SLAB deck in layer
    group ``group`` (x and y fractional, z in Å; ``cell`` the deck's cell parameters), by the operations
    CRYSTAL applies; None for a group CRYSTAL's operations were not proved for, or a chain or slab without
    its cell."""
    from mace.utils import lowdim_groups
    kind = {"MOLECULE": "point", "POLYMER": "rod", "SLAB": "layer"}.get(dim)
    if kind is None or not lowdim_groups.is_proved(kind, group):
        return None
    coords = np.asarray(pos, float)
    if kind == "layer":
        try:
            lengths = (float(cell["a"]), float(cell["b"]), float(cell["gamma"]))
        except (TypeError, ValueError, KeyError):
            return None
        if min(lengths[:2]) <= 0.0 or not 0.0 < lengths[2] < 180.0:
            return None
        species, full = lowdim_groups.expand_layer(group, numbers, coords, *lengths)
        return list(species), full.tolist()
    if kind == "point":
        species, full = lowdim_groups.expand("point", group, numbers, coords)
        return list(species), full.tolist()
    try:
        period = float(a)
    except (TypeError, ValueError):
        return None
    if period <= 0.0:
        return None
    coords[:, 0] *= period
    species, full = lowdim_groups.expand("rod", group, numbers, coords, period=period)
    full[:, 0] /= period
    return list(species), full.tolist()


def _block_structure(block: Dict[str, Any], dim: int) -> Optional[Dict[str, Any]]:
    params = block.get("params")
    if not params or not block["numbers"]:
        return None
    pos = np.asarray(block["positions"], float)
    numbers = [n % 100 for n in block["numbers"]]
    pbc = [i < dim for i in range(3)]
    if dim == 3:
        cell = cellpar_to_cell(params)
        return {"cell": cell, "frac": pos, "cart": pos @ cell, "numbers": numbers,
                "pbc": pbc}
    # low-dimensional: periodic directions fractional, the rest Cartesian.
    # A non-periodic cell vector spans just the atoms (a SLAB has no c): the
    # viewer draws the in-plane cell at the slab's faces, and adds vacuum
    # padding only when asked, so the vacuum direction never dominates.
    p = dict(params)
    span = np.ptp(pos[:, dim:], axis=0) if dim < 3 else []
    given = {}
    for i, key in enumerate(("a", "b", "c")):
        if i >= dim:
            # the file's own length along it (CRYSTAL prints its formal 500 Å), kept as its vacuum vector
            if params.get(key) and float(params[key]) > (span[i - dim] if len(span) else 0.0):
                given[i] = float(params[key])
            p[key] = float(max(span[i - dim], 0.5)) if len(span) else 0.5
    if dim == 0:
        p.update(alpha=90.0, beta=90.0, gamma=90.0)
    cell = cellpar_to_cell(p)
    cart = np.zeros_like(pos)
    for i in range(3):
        if i < dim:
            cart += np.outer(pos[:, i], cell[i])
        else:
            cart[:, i] += pos[:, i]
    # the drawn box starts at the lowest atom along each non-periodic axis
    origin = np.zeros(3)
    for i in range(dim, 3):
        origin += cell[i] / np.linalg.norm(cell[i]) * float(
            (cart @ (cell[i] / np.linalg.norm(cell[i]))).min())
    vv = [cell[i] / np.linalg.norm(cell[i]) * given[i] if i in given else None for i in range(3)]
    return {"cell": cell, "frac": None, "cart": cart, "numbers": numbers, "pbc": pbc,
            "origin": origin, "vacuum_vectors": vv}


# Pyykkö & Atsumi's single-bond radii (Chem. Eur. J. 15, 186, 2009) from Bk (97) to Og (118),
# where ase.data.covalent_radii (Cordero et al. 2008) has its 0.2 Å placeholder
_PYYKKO_HEAVY = (1.68, 1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21,
                 1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57)
# Cordero et al.'s covalent radii (Dalton Trans. 2008, 2832) from Fr (87) to Cm (96), the rows after
# mace.utils.ion_fragments' table of the same paper (H-Rn) ends
_CORDERO_FR_CM = (2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69)


def _cordero():
    """Cordero et al. 2008's radii by atomic number, 0 (the 0.2 Å placeholder) to Cm: the radii without ASE."""
    from mace.utils.ion_fragments import COVALENT_RADII, SYMBOLS
    return (0.2,) + tuple(COVALENT_RADII[s] for s in SYMBOLS[1:]) + _CORDERO_FR_CM


def _covalent(numbers):
    """Covalent radii (Å) by atomic number (CRYSTAL's 2xx ECP numbers too), complete to Og; ase.data's, or
    without ASE the same published values (``_cordero``), so a check that needs radii runs everywhere."""
    try:
        from ase.data import covalent_radii
    except ImportError:
        covalent_radii = _cordero()
    out = []
    for n in numbers:
        z = int(n) % 100 or int(n) if int(n) > 118 else int(n)
        out.append(_PYYKKO_HEAVY[z - 97] if 97 <= z <= 118 else float(covalent_radii[z]) if 0 <= z < len(covalent_radii) else 0.2)
    return np.array(out, float)
