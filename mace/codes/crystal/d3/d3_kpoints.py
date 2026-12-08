"""
K-point Data and Path Generation for CRYSTAL D3 Calculations

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group

This module contains:
- K-point coordinate dictionaries for all crystal systems
- Band path definitions and templates
- Path generation functions for different formats (labels, vectors, literature, SeeK-path)
- Crystal system classification utilities

Based on:
- CRYSTAL Tables 14.1 and 14.2 for k-point coordinates
- Setyawan & Curtarolo (2010) for comprehensive paths
- SeeK-path methodology for extended Bravais lattice paths
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import os
import re
import sys
from pathlib import Path
import numpy as np

# Try to import the accurate seekpath interface module
try:
    from .seekpath_interface import (
        get_accurate_bandpath, SEEKPATH_TOO_OLD,
        SEEKPATH_AVAILABLE as SEEKPATH_LIBRARY_AVAILABLE
    )
except ImportError:
    try:
        from .seekpath_interface import (
            get_accurate_bandpath, SEEKPATH_TOO_OLD,
            SEEKPATH_AVAILABLE as SEEKPATH_LIBRARY_AVAILABLE
        )
    except ImportError:
        SEEKPATH_LIBRARY_AVAILABLE = False
        get_accurate_bandpath = None
        SEEKPATH_TOO_OLD = None

# The one CRYSTAL dimensionality reader (mace/codes/crystal/dimensionality.py;
# no copy of it exists).
from mace.codes.crystal import dimensionality as _dimensionality

# seekpath is a required dependency: a 3D cell's SeeK-path band path is
# computed from the structure in CRYSTAL's basis (seekpath_interface). The
# static HPKOT tables below hold SeeK-path's numbers in SeeK-path's own
# standard cell, which for many lattices is not CRYSTAL's; they are written
# for a 3D cell only when asked for (--static-kpath, or this variable).
STATIC_KPATH_ENV = "MACE_STATIC_KPATH"


class SeekpathRequired(RuntimeError):
    """A 3D SeeK-path band path was asked for and seekpath is not installed."""


# The default automatic BAND path - Enter at opt2d3's "Select format", and the
# workflow's default configuration (``kpath_default``) - is SeeK-path (format
# 4) for a 3D crystal only. A slab or a polymer gets the high-symmetry label
# path (format 1), its default before 1.1.6: SeeK-path's path of the
# corresponding 3D group adds the primed time-reversal copies of a slab's
# segments in a non-centrosymmetric layer group (GAMMA-X-|-...-|-GAMMA-X'-...,
# six segments for three) and ran a polymer's chain from Gamma to the next
# Gamma ("0 0 0  4 0 0" at ISS 4). The label path is what 1.1.5 wrote for them.


def default_band_format(out_file: Optional[str]) -> str:
    """opt2d3's default path format: "1" (labels) for a slab or polymer
    output, "4" (SeeK-path) otherwise, as the one CRYSTAL reader reads the
    output (output_dimensionality; the workflow's route reads the same)."""
    return "1" if output_dimensionality(out_file) in (1, 2) else "4"


def default_label_band_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """A default SeeK-path BAND configuration as the label path (format 1):
    what a slab or polymer gets for the default."""
    out = {k: v for k, v in config.items()
           if k not in ("seekpath_full", "literature_path", "segments", "path_labels", "kpath_source",
                        "in_plane_labels")}
    out.update(path_method="labels", path="auto", labels="auto", shrink=0)
    return out


def static_kpath_requested() -> bool:
    """True when the static HPKOT path was asked for explicitly."""
    return os.environ.get(STATIC_KPATH_ENV, "").strip().lower() in ("1", "true", "yes", "on")


# A workflow preview's stand-in parent output (mace/workflow/projection.py, the
# GUI's step forms) holds the deck's unique atoms in its conventional cell, not
# a structure: SeeK-path run on it gives another lattice's path (a cF2 MgO read
# as tP). With this variable set the path is the static table path of the
# output's space group; the real step computes SeeK-path's from its output.
STAND_IN_KPATH_ENV = "MACE_STAND_IN_KPATH"


def stand_in_kpath() -> bool:
    """True when the output is a workflow preview's stand-in (MACE_STAND_IN_KPATH)."""
    return os.environ.get(STAND_IN_KPATH_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def request_static_kpath() -> None:
    """Ask for the static HPKOT path (opt2d3/opt2d12 --static-kpath).

    Set in the environment, so the scripts a run starts see it too.
    """
    os.environ[STATIC_KPATH_ENV] = "1"


def seekpath_required_message() -> str:
    """What to do when a 3D SeeK-path band path finds no seekpath."""
    state = (f"is {SEEKPATH_TOO_OLD} here, older than the 2.1.0 MACE needs"
             if SEEKPATH_TOO_OLD else "is not installed")
    pip = "pip install --upgrade seekpath" if SEEKPATH_TOO_OLD else "pip install seekpath"
    return (
        f"seekpath is required for a 3D SeeK-path k-path and {state} for "
        f"this Python ({sys.executable}). It computes the HPKOT path from the "
        "structure, in CRYSTAL's reciprocal basis.\n"
        f"  Install it:  {pip}\n"
        "  On a cluster, into the Python the job scripts use (mace site shows it: its "
        "Python modules, or the Python that runs MACE; see INSTALLATION.md):\n"
        f"    {pip.replace('install', 'install --user', 1)}\n"
        "  Or write the static HPKOT table path instead (SeeK-path's standard cell, "
        "which can differ from CRYSTAL's): rerun with --static-kpath, or set "
        f"{STATIC_KPATH_ENV}=1. No deck was written for this structure."
    )


def seekpath_failed_message(error: Exception) -> str:
    """What to do when seekpath is installed but fails for a 3D cell."""
    return (
        f"seekpath could not compute the 3D SeeK-path k-path for this structure "
        f"({error}). The static HPKOT tables are SeeK-path's numbers in SeeK-path's "
        "standard cell, which can differ from CRYSTAL's, so they are not written in "
        "its place without being asked for.\n"
        "  Write the static HPKOT table path instead: rerun with --static-kpath, or set "
        f"{STATIC_KPATH_ENV}=1; or choose a path that does not use seekpath (labels, "
        "k-point vectors, literature, custom). No deck was written for this structure."
    )


def _seekpath_library_failed(out_file: Optional[str], error: Exception) -> None:
    """Stop a 3D cell's path when the seekpath library failed for it.

    Raises SeekpathRequired unless the static path was asked for; a slab or
    polymer (which do not need seekpath), an opt-in, and a path that names no
    readable output (no cell was given to seekpath) fall back, with a warning
    that says why.
    """
    if (_readable_3d_output(out_file) and not static_kpath_requested()):
        raise SeekpathRequired(seekpath_failed_message(error)) from error
    print(f"  Warning: seekpath library failed ({error}), falling back to static data")


def _readable_3d_output(out_file: Optional[str]) -> bool:
    """True for an output file that exists and is of a 3D cell."""
    return bool(out_file) and Path(out_file).is_file() and output_dimensionality(out_file) == 3


def check_seekpath_path(out_file: Optional[str]) -> None:
    """Raise SeekpathRequired when a 3D SeeK-path path cannot be computed:
    seekpath is missing, or it fails for this cell (and the static path was
    not asked for). For a check made before a deck is written."""
    require_seekpath_for(out_file)
    if (_seekpath_usable() and not static_kpath_requested()
            and _readable_3d_output(out_file)):
        import contextlib
        import io
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                get_accurate_bandpath(out_file)
        except Exception as e:
            raise SeekpathRequired(seekpath_failed_message(e)) from e


def output_dimensionality(out_file: Optional[str]) -> int:
    """3, 2 (slab), 1 (polymer or helix) or 0 (molecule) for a CRYSTAL output,
    as the one CRYSTAL reader reads it (the DIMENSIONALITY line of the system
    computed, a properties run's 500 A cell, the banner); 3 when the file
    cannot be read or shows none of them."""
    if not out_file:
        return 3
    value = _dimensionality.of_output(out_file)[0]
    return 3 if value is None else value


def _seekpath_usable() -> bool:
    return bool(SEEKPATH_LIBRARY_AVAILABLE) and get_accurate_bandpath is not None


def require_seekpath_for(out_file: Optional[str]) -> None:
    """Stop a 3D SeeK-path path that would need seekpath and cannot have it.

    The library is used for a cell read from an output file. A slab never
    uses it and a polymer's path is cut to its chain axis, so neither needs
    it; without an output there is no structure to give it. Raises
    SeekpathRequired for a 3D cell unless the static path was asked for.
    """
    if (out_file and not _seekpath_usable() and not static_kpath_requested()
            and output_dimensionality(out_file) == 3):
        raise SeekpathRequired(seekpath_required_message())


# Lattice-dependent static points from the cell (numpy only)
try:
    from .hpkot_static import (FAMILY_CENTRING, NotInHpkotSetting, crystal_points,
                               crystal_reciprocal, hpkot_key, parametric_names)
except ImportError:
    from .hpkot_static import (FAMILY_CENTRING, NotInHpkotSetting, crystal_points,
                              crystal_reciprocal, hpkot_key, parametric_names)

# The computed-geometry reader (numpy only; seekpath is not needed for it)
try:
    from .seekpath_interface import _geometry_blocks, select_geometry_block, expansion_before
except ImportError:
    try:
        from .seekpath_interface import _geometry_blocks, select_geometry_block, expansion_before
    except ImportError:
        _geometry_blocks = select_geometry_block = expansion_before = None


# Centrosymmetric space groups (with inversion symmetry)
CENTROSYMMETRIC_SPACE_GROUPS = {
    2, 10, 11, 12, 13, 14, 15, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 123, 124, 125, 126, 
    127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 147, 148, 
    162, 163, 164, 165, 166, 167, 175, 176, 191, 192, 193, 194, 200, 201, 202, 203, 204, 205, 
    206, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230
}


# CRYSTAL-supported high-symmetry k-point labels from Tables 14.1 and 14.2
# Note: Using "GAMMA" instead of "G" to avoid collision with parametric G point in tI2/mC2
CRYSTAL_KPOINT_LABELS = {
    "P Cubic": {
        "GAMMA": "Γ (0, 0, 0)",
        "M": "(1/2, 1/2, 0)",
        "R": "(1/2, 1/2, 1/2)",
        "X": "(0, 1/2, 0)"
    },
    "FC Cubic": {
        "GAMMA": "Γ (0, 0, 0)",
        "X": "(1/2, 0, 1/2)",
        "L": "(1/2, 1/2, 1/2)",
        "W": "(1/2, 1/4, 3/4)"
    },
    "BC Cubic": {
        "GAMMA": "Γ (0, 0, 0)",
        "H": "(1/2, -1/2, 1/2)",
        "P": "(1/4, 1/4, 1/4)",
        "N": "(0, 0, 1/2)"
    },
    "Hexagonal or P Trigonal": {
        "GAMMA": "Γ (0, 0, 0)",
        "M": "(1/2, 0, 0)",
        "K": "(1/3, 1/3, 0)",
        "A": "(0, 0, 1/2)",
        "L": "(1/2, 0, 1/2)",
        "H": "(1/3, 1/3, 1/2)"
    },
    "Rhombohedral (R Trigonal)": {
        "GAMMA": "Γ (0, 0, 0)",
        "T": "(1/2, 1/2, -1/2)",
        "F": "(0, 1/2, 1/2)",
        "L": "(0, 0, 1/2)"
    },
    "P Monoclinic": {
        "GAMMA": "Γ (0, 0, 0)",
        "A": "(1/2, -1/2, 0)",
        "B": "(1/2, 0, 0)",
        "C": "(0, 1/2, 1/2)",
        "D": "(1/2, 0, 1/2)",
        "E": "(1/2, -1/2, 1/2)",
        "Y": "(0, 1/2, 0)",
        "Z": "(0, 0, 1/2)"
    },
    "AC Monoclinic": {
        "GAMMA": "Γ (0, 0, 0)",
        "A": "(1/2, 0, 0)",
        "Y": "(0, 1/2, 1/2)",
        "M": "(1/2, 1/2, 1/2)"
    },
    "P Orthorhombic": {
        "GAMMA": "Γ (0, 0, 0)",
        "S": "(1/2, 1/2, 0)",
        "T": "(0, 1/2, 1/2)",
        "U": "(1/2, 0, 1/2)",
        "R": "(1/2, 1/2, 1/2)",
        "X": "(1/2, 0, 0)",
        "Y": "(0, 1/2, 0)",
        "Z": "(0, 0, 1/2)"
    },
    "FC Orthorhombic": {
        "GAMMA": "Γ (0, 0, 0)",
        "Z": "(1/2, 1/2, 0)",
        "Y": "(1/2, 0, 1/2)",
        "T": "(1, 1/2, 1/2)"
    },
    "AC Orthorhombic": {
        "GAMMA": "Γ (0, 0, 0)",
        "S": "(0, 1/2, 0)",
        "T": "(1/2, 1/2, 1/2)",
        "R": "(0, 1/2, 1/2)",
        "Y": "(1/2, 1/2, 0)",
        "Z": "(0, 0, 1/2)"
    },
    "BC Orthorhombic": {
        "GAMMA": "Γ (0, 0, 0)",
        "S": "(1/2, 0, 0)",
        "T": "(0, 0, 1/2)",
        "R": "(0, 1/2, 0)",
        "X": "(1/2, -1/2, 1/2)",
        "W": "(1/4, 1/4, 1/4)"
    },
    "P Tetragonal": {
        "GAMMA": "Γ (0, 0, 0)",
        "M": "(1/2, 1/2, 0)",
        "R": "(0, 1/2, 1/2)",
        "A": "(1/2, 1/2, 1/2)",
        "X": "(0, 1/2, 0)",
        "Z": "(0, 0, 1/2)"
    },
    "BC Tetragonal": {
        "GAMMA": "Γ (0, 0, 0)",
        "M": "(1/2, 1/2, -1/2)",
        "P": "(1/2, 1/2, 1/2)",
        "X": "(0, 0, 1/2)"
    }
}


def get_crystal_supported_labels(crystal_system: str, lattice_type: str = "P") -> Dict[str, str]:
    """
    Get CRYSTAL-supported k-point labels for a given crystal system and lattice type.
    
    Args:
        crystal_system: Crystal system (CUBIC, HEXAGONAL, TETRAGONAL, etc.)
        lattice_type: Lattice centering (P, F, I, C, R, etc.)
        
    Returns:
        Dictionary of label: description
    """
    # Map crystal system and lattice type to CRYSTAL label key
    system_map = {
        ("CUBIC", "P"): "P Cubic",
        ("CUBIC", "F"): "FC Cubic",
        ("CUBIC", "I"): "BC Cubic",
        ("HEXAGONAL", "P"): "Hexagonal or P Trigonal",
        ("TRIGONAL", "P"): "Hexagonal or P Trigonal",
        ("TRIGONAL", "R"): "Rhombohedral (R Trigonal)",
        ("MONOCLINIC", "P"): "P Monoclinic",
        ("MONOCLINIC", "C"): "AC Monoclinic",
        ("MONOCLINIC", "A"): "AC Monoclinic",
        ("ORTHORHOMBIC", "P"): "P Orthorhombic",
        ("ORTHORHOMBIC", "F"): "FC Orthorhombic",
        ("ORTHORHOMBIC", "C"): "AC Orthorhombic",
        ("ORTHORHOMBIC", "A"): "AC Orthorhombic",
        ("ORTHORHOMBIC", "I"): "BC Orthorhombic",
        ("TETRAGONAL", "P"): "P Tetragonal",
        ("TETRAGONAL", "I"): "BC Tetragonal",
    }
    
    # Normalize crystal system
    crystal_system = crystal_system.upper()
    lattice_type = lattice_type.upper()
    
    # Get the key for CRYSTAL_KPOINT_LABELS
    key = system_map.get((crystal_system, lattice_type))
    
    if key and key in CRYSTAL_KPOINT_LABELS:
        return CRYSTAL_KPOINT_LABELS[key]
    else:
        # Return default cubic labels as fallback
        return CRYSTAL_KPOINT_LABELS["P Cubic"]


# Cell parameter analysis functions for extended Bravais lattice determination
def determine_triclinic_variant(a: float, b: float, c: float, 
                               alpha: float, beta: float, gamma: float) -> str:
    """
    Determine whether triclinic cell should use aP2 or aP3.
    Based on SeeK-path's Niggli reduction criteria.
    
    Args:
        a, b, c: Lattice parameters in Angstroms
        alpha, beta, gamma: Lattice angles in degrees
        
    Returns:
        "aP2" or "aP3" based on cell analysis
    """
    # Convert to radians
    alpha_rad = np.radians(alpha)
    beta_rad = np.radians(beta) 
    gamma_rad = np.radians(gamma)
    
    # Check aP2 conditions
    # aP2 is used when all angles have cosines > 0 (all angles < 90°)
    # or all angles have cosines < 0 (all angles > 90°)
    cos_alpha = np.cos(alpha_rad)
    cos_beta = np.cos(beta_rad)
    cos_gamma = np.cos(gamma_rad)
    
    if (cos_alpha > 0 and cos_beta > 0 and cos_gamma > 0) or \
       (cos_alpha < 0 and cos_beta < 0 and cos_gamma < 0):
        return "aP2"
    else:
        return "aP3"


def determine_orthorhombic_f_variant(a: float, b: float, c: float) -> str:
    """
    Determine which oF variant SeeK-path (HPKOT) takes for this cell.

    HPKOT orders the axes a < b < c and takes oF1 when 1/a^2 > 1/b^2 + 1/c^2,
    oF2 when 1/c^2 > 1/a^2 + 1/b^2, else oF3 (hpkot_static.hpkot_variant).
    The variant used to follow the shortest axis alone, which for CRYSTAL's
    a < b < c cells always gave oF1, the oF3 cells included.

    Args:
        a, b, c: Lattice parameters in Angstroms

    Returns:
        "oF1", "oF2", or "oF3"
    """
    a, b, c = sorted((a, b, c))
    if 1 / a ** 2 > 1 / b ** 2 + 1 / c ** 2:
        return "oF1"
    if 1 / c ** 2 > 1 / a ** 2 + 1 / b ** 2:
        return "oF2"
    return "oF3"


def determine_orthorhombic_i_variant(a: float, b: float, c: float) -> str:
    """
    Determine which oI variant based on axis relationships.
    
    Args:
        a, b, c: Lattice parameters in Angstroms
        
    Returns:
        "oI1", "oI2", or "oI3" based on axis ordering
    """
    # Sort axes to determine relationships
    axes = [(a, 'a'), (b, 'b'), (c, 'c')]
    axes.sort(key=lambda x: x[0])
    
    # oI1: Default when axes are in standard order
    # oI2: When specific axis relationships exist
    # oI3: Special case for certain symmetries
    
    # For now, use simplified logic
    # TODO: Implement full SeeK-path criteria
    return "oI1"


# C-centered orthorhombic groups whose symmetry does not tell a from b: spglib
# standardizes their cells with a < b, so SeeK-path takes oC1 for every cell
# (hpkot_static.crystal_points then evaluates oC1 on the swapped axes)
AB_SYMMETRIC_C_GROUPS = {20, 21, 35, 37, 65, 66, 67, 68}


def determine_orthorhombic_s_variant(a: float, b: float, c: float, space_group: Optional[int] = None) -> str:
    """
    Determine which oS (base-centered orthorhombic) variant.
    
    Args:
        a, b, c: Lattice parameters in Angstroms
        
    Returns:
        "oS1" or "oS2" based on cell analysis
    """
    # SeeK-path (hpkot.get_path, HPKOT Table 2): a C-centered orthorhombic
    # conventional cell (C face a x b) is oC1 when a <= b, else oC2, in
    # spglib's standard cell, which has a < b where the group allows either.
    # MACE's static table names oC1 "oS1"; oC2 has its own entry. Both are
    # evaluated for the cell and moved to CRYSTAL's basis (hpkot_static).
    if space_group in AB_SYMMETRIC_C_GROUPS:
        return "oS1"
    return "oS1" if a <= b else "oC2"


def determine_tetragonal_i_variant(a: float, c: float) -> str:
    """
    Determine tI variant based on c/a ratio.
    
    Args:
        a: a=b lattice parameter in Angstroms
        c: c lattice parameter in Angstroms
        
    Returns:
        "tI1" if c/a < 1, "tI2" if c/a > 1
    """
    if c/a < 1.0:
        return "tI1"
    else:
        return "tI2"


def determine_hexagonal_r_variant(a: float, c: float, alpha: float = None) -> str:
    """
    Determine hR variant as SeeK-path (HPKOT, Table 2) does.

    Args:
        a: a=b lattice parameter in Angstroms (hexagonal axes), or the
           rhombohedral cell edge when alpha is given
        c: c lattice parameter in Angstroms (hexagonal axes)
        alpha: rhombohedral angle in degrees, for parameters in
           rhombohedral axes (a = b = c, alpha = beta = gamma)

    Returns:
        "hR1" if sqrt(3) a < sqrt(2) c (hexagonal axes), i.e. c/a > sqrt(3/2),
        which in rhombohedral axes is alpha < 90 degrees; "hR2" otherwise
    """
    if alpha is not None:
        return "hR1" if alpha < 90.0 else "hR2"
    if np.sqrt(3) * a < np.sqrt(2) * c:
        return "hR1"
    else:
        return "hR2"


def determine_cubic_f_variant(sg: int) -> str:
    """
    Determine cF variant based on space group.
    
    Args:
        sg: Space group number
        
    Returns:
        "cF1" or "cF2" based on space group
    """
    # SeeK-path (HPKOT): cF1 for the face-centered groups below 207 (196, 202,
    # 203), cF2 for 207-230 (209, 210, 216, 219, 225-228), as for cP1/cP2
    return "cF1" if sg <= 206 else "cF2"


def determine_cubic_i_variant(sg: int) -> str:
    """
    Determine cI variant based on space group.
    
    Args:
        sg: Space group number
        
    Returns:
        "cI1" (every body-centered cubic group)
    """
    # SeeK-path (HPKOT) has a single body-centered cubic variant
    return "cI1"


def determine_monoclinic_variant(sg: int, a: float, b: float, c: float,
                                beta: float, unique_axis: str = 'b') -> str:
    """
    Determine monoclinic variant based on cell parameters and unique axis.
    
    Args:
        sg: Space group number
        a, b, c: Lattice parameters
        beta: Monoclinic angle (degrees)
        unique_axis: Which axis is unique ('b' standard, 'c' alternative)
        
    Returns:
        Monoclinic variant symbol
    """
    # For primitive monoclinic
    if sg not in (5, 8, 9, 12, 15):  # P lattice (C: 5, 8, 9, 12, 15)
        if unique_axis == 'b':
            # Check angle to determine mP1 vs alternatives
            if beta > 90:
                return "mP1"
            else:
                return "mP1"  # Could be different variant
        else:
            return "mP1"  # c-unique setting
    else:  # C/A centered
        return "mS1"


#: T-N11: more than one deck beside an output is its own (own_deck)
SEVERAL_DECKS = "{stem}: {n} decks of this run are beside it ({decks}); none is taken. Copy the one to use to {own}."


class SeveralDecks(RuntimeError):
    """More than one deck beside an output is its own: none is taken (the message is SEVERAL_DECKS)."""


def own_decks(out_file) -> List[Path]:
    """The decks beside ``out_file`` that are its own: the deck of its stem (``NiO_sp.d12`` for ``NiO_sp.out``)
    alone when it is there; else every ``.d12`` whose material name (``mace.core.names.name``) is the output's and
    whose stem is that name in one of the forms MACE writes (``names.FORMS``: ``NiO``, ``NiO_opt``, ``NiO_sp``, ...).
    Never a deck whose name only starts the same (``NiO2.d12``) or shares the stem's first token."""
    if not out_file:
        return []
    from mace.core import names
    out = Path(out_file)
    exact = out.with_suffix(".d12")
    if exact.is_file():
        return [exact]
    material = names.name(out)
    forms = {names.fold(f.build(material)) for f in names.FORMS if f.reads_back}
    try:
        listed = sorted(out.parent.iterdir())
    except OSError:
        return []
    return [p for p in listed if p.suffix == ".d12" and names.fold(p.stem) in forms and p.is_file()
            and names.fold(names.name(p)) == names.fold(material)]


def own_deck(out_file) -> Optional[Path]:
    """The output's own deck (``own_decks``), None when it has none; ``SeveralDecks`` when more than one is its own
    (the command stops: which one wrote the run is not known)."""
    decks = own_decks(out_file)
    if len(decks) > 1:
        out = Path(out_file)
        raise SeveralDecks(SEVERAL_DECKS.format(stem=out.stem, n=len(decks), decks=", ".join(p.name for p in decks),
                                                own=out.with_suffix(".d12").name))
    return decks[0] if decks else None


#: a bare fort.9 (or fort.98) beside more than one output is not taken (CRYSTALOptToD3, gui/setup.find_wavefunction)
BARE_WAVEFUNCTION = ("Note: {name} is beside {out} and {n} other {outputs}, so MACE cannot tell which run wrote it: "
                     "copy it to {own} to use it.")


def other_outputs(out_file) -> List[Path]:
    """The other CRYSTAL outputs (``.out``) in the folder of ``out_file``, a SLURM log (``slurm-*.out``) left out: a
    bare ``fort.9`` or ``fort.98`` beside them may be any of theirs, so it is taken only when there is none."""
    out = Path(out_file)
    try:
        listed = sorted(out.parent.iterdir())
    except OSError:
        return []
    me = out.resolve()
    return [p for p in listed if p.suffix == ".out" and not p.name.startswith("slurm-") and p.is_file()
            and p.resolve() != me]


def extract_and_process_shrink(out_file: str, base_name: str,
                              input_dir: Path, config: Dict[str, Any],
                              default_shrink: int = 16) -> int:
    """Extract shrink factor from D12 file or calculate from lattice parameters.

    Args:
        out_file: Path to output file for lattice parameter extraction
        base_name: not used (the deck is the output's own: own_deck); kept for the callers
        input_dir: not used, as base_name
        config: Configuration dictionary (may contain existing shrink value)
        default_shrink: Default shrink value if no extraction possible

    Returns:
        Shrink factor (always even for cleaner k-paths)
    """
    shrink = config.get("shrink", default_shrink)
    # Configs use "auto" (a string) to mean "derive it" — coerce any
    # non-numeric marker to the default so the comparisons below don't
    # TypeError when every extraction path fails (e.g. MOLECULE outputs
    # with no SHRINK and no lattice parameters)
    if not isinstance(shrink, int):
        try:
            shrink = int(shrink)
        except (TypeError, ValueError):
            shrink = default_shrink

    # Try to extract shrink from the output's own D12 file first
    d12_path = own_deck(out_file)

    if d12_path is not None:
        # Extract shrink from D12
        with open(d12_path, 'r') as f:
            d12_content = f.read()
        
        # Match SHRINK line and following lines
        shrink_match = re.search(r'^SHRINK\s*\n\s*(\d+)(?:\s+(\d+))?\s*\n(?:\s*(\d+)\s+(\d+)\s+(\d+))?', 
                                d12_content, re.MULTILINE)
        if shrink_match:
            first_val = int(shrink_match.group(1))
            second_val = int(shrink_match.group(2)) if shrink_match.group(2) else None
            
            if first_val == 0 and shrink_match.group(3):
                # SHRINK 0 format with k-points on next line
                k1 = int(shrink_match.group(3))
                k2 = int(shrink_match.group(4))
                k3 = int(shrink_match.group(5))
                # Use maximum k value for band structures
                original_shrink = max(k1, k2, k3)
                print(f"    Found SHRINK 0 format with k-points: {k1} {k2} {k3}")
            elif second_val is not None:
                # Standard SHRINK IS IPMG format
                original_shrink = first_val  # Use IS value
            else:
                # Single value format
                original_shrink = first_val
            
            # Check for valid shrink value
            if original_shrink <= 0:
                print(f"    Warning: Invalid shrink factor {original_shrink} in D12 file, will use calculated value")
            else:
                # Round to nearest even number for cleaner k-paths
                if original_shrink % 2 == 1:
                    shrink = original_shrink + 1
                    print(f"    Using shrink factor {shrink} (rounded from {original_shrink} to even number)")
                else:
                    shrink = original_shrink
                    print(f"    Using shrink factor {shrink} from original D12 file")
                return shrink
    
    # Try to extract SHRINK from output file before calculating from lattice
    if out_file and Path(out_file).exists():
        with open(out_file, 'r') as f:
            content = f.read()
        
        # Look for SHRINK in output file (e.g., "SHRINK. FACT.(MONKH.)   12 12 12")
        out_shrink_match = re.search(r'SHRINK\.\s*FACT\.\(MONKH\.\)\s*(\d+)\s+(\d+)\s+(\d+)', content)
        if out_shrink_match:
            k1 = int(out_shrink_match.group(1))
            k2 = int(out_shrink_match.group(2))
            k3 = int(out_shrink_match.group(3))
            original_shrink = max(k1, k2, k3)
            print(f"    Found SHRINK in output file: {k1} {k2} {k3}")
            
            if original_shrink > 0:
                # Round to nearest even number for cleaner k-paths
                if original_shrink % 2 == 1:
                    shrink = original_shrink + 1
                    print(f"    Using shrink factor {shrink} (rounded from {original_shrink} to even number)")
                else:
                    shrink = original_shrink
                    print(f"    Using shrink factor {shrink} from output file")
                return shrink
    
    # If we couldn't extract shrink and it's still default, calculate it
    if shrink == default_shrink and out_file and Path(out_file).exists():
        # Try to extract lattice parameters from output file
        with open(out_file, 'r') as f:
            content = f.read()
        
        # The cell fort.9 holds (the computed geometry block: a SUPERCEL
        # supercell, an optimized cell), not the first one printed (the
        # input's); the first lattice parameters only when there is none
        computed = None
        if _geometry_blocks is not None:
            block, _ = select_geometry_block(_geometry_blocks(content.split('\n')),
                                             content.split('\n'))
            if block is not None and block['params'] is not None:
                computed = block['params']
        lattice_match = None
        if computed is None:
            lattice_match = re.search(r'LATTICE PARAMETERS.*?\n\s*A\s+B\s+C\s+ALPHA\s+BETA\s+GAMMA.*?\n\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)', content, re.DOTALL)
            if not lattice_match:
                # Try PRIMITIVE CELL pattern
                lattice_match = re.search(r'PRIMITIVE CELL.*?\n\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)', content, re.DOTALL)

        if computed is not None or lattice_match:
            if computed is not None:
                a, b, c = computed['a'], computed['b'], computed['c']
            else:
                a = float(lattice_match.group(1))
                b = float(lattice_match.group(2))
                c = float(lattice_match.group(3))
            
            # Calculate shrink factors using a*k > 60 rule for band structures
            ka = max(2, int(60.0 / a))
            kb = max(2, int(60.0 / b))
            kc = max(2, int(60.0 / c))
            
            # Use maximum for uniform sampling
            shrink = max(ka, kb, kc)
            
            # Round to nearest even number
            if shrink % 2 == 1:
                shrink = shrink + 1
            
            print(f"    Calculated shrink factor {shrink} from a*k > 60 rule (rounded to even)")
            return shrink
    
    # Ensure shrink is never 0 and is even
    if shrink <= 0:
        shrink = default_shrink
        print(f"    Warning: Invalid shrink factor detected, using default {shrink}")
    
    if shrink % 2 == 1:
        shrink = shrink + 1
        print(f"    Using shrink factor {shrink} (rounded to even number)")
    
    return shrink


def get_minimum_shrink_for_segments(frac_segments: List[List[float]]) -> int:
    """Determine minimum shrink factor needed to represent all k-points as integers.

    Args:
        frac_segments: List of k-point segments with fractional coordinates

    Returns:
        Minimum shrink factor (always even, minimum 4 for paths with 1/4 coordinates)
    """
    from fractions import Fraction

    max_denominator = 1
    for seg in frac_segments:
        for coord in seg:
            if coord != 0:
                # Convert to fraction and get denominator
                frac = Fraction(coord).limit_denominator(1000)
                max_denominator = max(max_denominator, frac.denominator)

    # Round up to next even number
    min_shrink = max_denominator
    if min_shrink % 2 == 1:
        min_shrink += 1

    # Minimum of 4 for robustness (handles 1/2, 1/4 coordinates)
    return max(4, min_shrink)


def exact_shrink_step(coords, max_denominator: int = 12) -> int:
    """Smallest step a shrink factor must be a multiple of for exact coordinates.

    Crystallographic special points have small rational coordinates (1/2,
    1/3, 1/4, 3/8, 2/3, ...). A shrink that is not a multiple of every such
    denominator rounds them (1/3 * 16 = 5.33 -> 5, i.e. 0.3125 instead of
    1/3). Returns the least common multiple of those denominators; parametric
    coordinates with no small-denominator form do not contribute.
    """
    from fractions import Fraction
    from math import gcd

    step = 1
    for coord in coords:
        if abs(coord) < 1e-10:
            continue
        frac = Fraction(coord).limit_denominator(max_denominator)
        if abs(float(frac) - coord) < 1e-6:
            step = step * frac.denominator // gcd(step, frac.denominator)
    return step


def round_up_to_exact_shrink(shrink: int, step: int) -> int:
    """Raise shrink to the next multiple of step (and of 2 when shrink is even)."""
    from math import gcd

    if shrink % 2 == 0:
        step = step * 2 // gcd(step, 2)
    if shrink % step:
        shrink = (shrink // step + 1) * step
    return shrink


def scale_kpoint_segments(frac_segments: List[List[float]], shrink: int) -> tuple:
    """Scale fractional k-point coordinates to integers based on shrink factor.

    Args:
        frac_segments: List of k-point segments with fractional coordinates
        shrink: Shrink factor for scaling

    Returns:
        Tuple of (coord_segments, adjusted_shrink) where:
            - coord_segments: List of k-point segments with integer coordinates
            - adjusted_shrink: The shrink factor used (may be adjusted if input was insufficient)
    """
    # Safeguard against invalid shrink values
    if shrink <= 0:
        print(f"WARNING: Invalid shrink factor {shrink}, using default 16")
        shrink = 16

    # A shrink (from 4) that already puts every point on an integer is kept
    # as it is: the seekpath library route chooses its ISS that way, and it
    # can be odd (785), which the rounding-up below would replace.
    if shrink >= 4 and all(abs(coord * shrink - round(coord * shrink)) < 1e-6
                           for seg in frac_segments for coord in seg):
        return [[int(round(coord * shrink)) for coord in seg] for seg in frac_segments], shrink

    # Check if shrink is sufficient for the given coordinates
    min_shrink = get_minimum_shrink_for_segments(frac_segments)
    if shrink < min_shrink:
        print(f"WARNING: Shrink factor {shrink} insufficient for k-path coordinates")
        print(f"         Minimum required: {min_shrink} (to represent fractional coordinates like 1/4)")
        print(f"         Adjusting shrink to {min_shrink}")
        shrink = min_shrink

    # Every rational special point (1/3, 1/4, 3/8, ...) must land on an
    # integer: raise the shrink to a common multiple of their denominators,
    # the same way an insufficient shrink is raised above.
    coords = [c for seg in frac_segments for c in seg]
    step = exact_shrink_step(coords)
    exact = round_up_to_exact_shrink(shrink, step)
    if not all(abs(c * exact - round(c * exact)) < 1e-6 for c in coords):
        # A point with a finer denominator than the special points (an
        # edited 0.123 raised the shrink to 1000): a multiple of the special
        # points' step alone moves it (1008 writes 0.123 as 124/1008). Take a
        # common multiple of both, so that point stays exact too.
        from math import gcd
        both = step * min_shrink // gcd(step, min_shrink)
        if all(abs(c * both - round(c * both)) < 1e-6 for c in coords):
            step = both
            exact = round_up_to_exact_shrink(shrink, step)
    if exact != shrink:
        print(f"WARNING: Shrink factor {shrink} cannot represent the k-path points exactly")
        print(f"         Adjusting shrink to {exact} (a multiple of {step})")
        shrink = exact

    coord_segments = []
    for seg in frac_segments:
        scaled_seg = [int(round(coord * shrink)) for coord in seg]
        coord_segments.append(scaled_seg)
    return coord_segments, shrink


# High-symmetry point paths for different crystal systems
# Based on the d3_input templates from create_band_d3.py
BAND_PATHS = {
    # Triclinic (SG 1-2)
    "triclinic": ["V", "Y", "GAMMA", "Z", "T", "R", "GAMMA", "X", "U", "GAMMA"],

    # Monoclinic (SG 3-15)
    "monoclinic_simple": ["A", "GAMMA", "B", "C", "GAMMA", "D", "E", "GAMMA", "Y", "Z", "GAMMA"],
    "monoclinic_ac": ["A", "GAMMA", "Y", "M", "GAMMA"],

    # Orthorhombic (SG 16-74)
    "orthorhombic_simple": ["S", "GAMMA", "T", "U", "GAMMA", "R", "X", "GAMMA", "Y", "Z", "GAMMA"],
    "orthorhombic_ab": ["S", "GAMMA", "T", "R", "GAMMA", "Y", "Z", "GAMMA"],
    "orthorhombic_bc": ["S", "GAMMA", "T", "R", "GAMMA", "X", "W", "GAMMA"],
    "orthorhombic_fc": ["Z", "GAMMA", "Y", "T", "GAMMA"],

    # Tetragonal (SG 75-142)
    "tetragonal_simple": ["M", "GAMMA", "R", "A", "GAMMA", "X", "Z", "GAMMA"],
    "tetragonal_bc": ["M", "GAMMA", "P", "X", "GAMMA"],

    # Hexagonal (SG 143-194)
    "hexagonal": ["M", "GAMMA", "K", "A", "GAMMA", "L", "H", "GAMMA"],

    # Rhombohedral (R lattice in hexagonal setting)
    "rhombohedral": ["T", "GAMMA", "F", "L", "GAMMA"],

    # Cubic (SG 195-230)
    "cubic_simple": ["M", "GAMMA", "R", "X", "GAMMA"],
    "cubic_fc": ["X", "GAMMA", "L", "W", "GAMMA"],
    "cubic_bc": ["H", "GAMMA", "P", "N", "GAMMA"]
}


# K-point coordinate dictionaries for all crystal systems
# Based on standard crystallographic conventions and CRYSTAL d3 templates

KPOINT_COORDINATES = {
    # Cubic systems (from Table 14.1)
    "cubic_simple": {
        "GAMMA": [0.0, 0.0, 0.0],
        "M": [0.5, 0.5, 0.0],    # [1/2, 1/2, 0]
        "R": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2]
        "X": [0.0, 0.5, 0.0],    # [0, 1/2, 0]
    },
    "cubic_fc": {
        "GAMMA": [0.0, 0.0, 0.0],
        "X": [0.5, 0.0, 0.5],    # [1/2, 0, 1/2] - Table 14.1
        "L": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2] - Table 14.1
        "W": [0.5, 0.25, 0.75],  # [1/2, 1/4, 3/4] - Table 14.1
        # K and U are NOT in CRYSTAL23 Table 14.1 - they are literature points added in get_literature_kpath_vectors()
    },
    "cubic_bc": {
        "GAMMA": [0.0, 0.0, 0.0],
        "H": [0.5, -0.5, 0.5],   # [1/2, -1/2, 1/2]
        "P": [0.25, 0.25, 0.25], # [1/4, 1/4, 1/4]
        "N": [0.0, 0.0, 0.5],    # [0, 0, 1/2]
    },

    # Hexagonal/P Trigonal system (from Table 14.1)
    "hexagonal": {
        "GAMMA": [0.0, 0.0, 0.0],
        "M": [0.5, 0.0, 0.0],    # [1/2, 0, 0]
        "K": [1/3, 1/3, 0.0],    # [1/3, 1/3, 0]
        "A": [0.0, 0.0, 0.5],    # [0, 0, 1/2]
        "L": [0.5, 0.0, 0.5],    # [1/2, 0, 1/2]
        "H": [1/3, 1/3, 0.5],    # [1/3, 1/3, 1/2]
    },

    # Tetragonal systems (from Table 14.2)
    "tetragonal_simple": {
        "GAMMA": [0.0, 0.0, 0.0],
        "M": [0.5, 0.5, 0.0],    # [1/2, 1/2, 0]
        "R": [0.0, 0.5, 0.5],    # [0, 1/2, 1/2]
        "A": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2]
        "X": [0.0, 0.5, 0.0],    # [0, 1/2, 0]
        "Z": [0.0, 0.0, 0.5],    # [0, 0, 1/2]
    },
    "tetragonal_bc": {
        "GAMMA": [0.0, 0.0, 0.0],
        "M": [0.5, 0.5, -0.5],   # [1/2, 1/2, -1/2] - Table 14.2
        "P": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2] - Table 14.2
        "X": [0.0, 0.0, 0.5],    # [0, 0, 1/2] - Table 14.2
    },

    # Orthorhombic systems (from Table 14.2)
    "orthorhombic_simple": {
        "GAMMA": [0.0, 0.0, 0.0],
        "S": [0.5, 0.5, 0.0],    # [1/2, 1/2, 0]
        "T": [0.0, 0.5, 0.5],    # [0, 1/2, 1/2]
        "U": [0.5, 0.0, 0.5],    # [1/2, 0, 1/2]
        "R": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2]
        "X": [0.5, 0.0, 0.0],    # [1/2, 0, 0]
        "Y": [0.0, 0.5, 0.0],    # [0, 1/2, 0]
        "Z": [0.0, 0.0, 0.5],    # [0, 0, 1/2]
    },
    "orthorhombic_fc": {
        "GAMMA": [0.0, 0.0, 0.0],
        "Z": [0.5, 0.5, 0.0],    # [1/2, 1/2, 0] - Table 14.2
        "Y": [0.5, 0.0, 0.5],    # [1/2, 0, 1/2] - Table 14.2
        "T": [1.0, 0.5, 0.5],    # [1, 1/2, 1/2] - Table 14.2
    },
    "orthorhombic_ab": {
        "GAMMA": [0.0, 0.0, 0.0],
        "S": [0.0, 0.5, 0.0],    # [0, 1/2, 0] - Table 14.2
        "T": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2] - Table 14.2
        "R": [0.0, 0.5, 0.5],    # [0, 1/2, 1/2] - Table 14.2
        "Y": [0.5, 0.5, 0.0],    # [1/2, 1/2, 0] - Table 14.2
        "Z": [0.0, 0.0, 0.5],    # [0, 0, 1/2] - Table 14.2
    },
    "orthorhombic_bc": {
        "GAMMA": [0.0, 0.0, 0.0],
        "S": [0.5, 0.0, 0.0],    # [1/2, 0, 0] - Table 14.2
        "T": [0.0, 0.0, 0.5],    # [0, 0, 1/2] - Table 14.2
        "R": [0.0, 0.5, 0.0],    # [0, 1/2, 0] - Table 14.2
        "X": [0.5, -0.5, 0.5],   # [1/2, -1/2, 1/2] - Table 14.2
        "W": [0.25, 0.25, 0.25], # [1/4, 1/4, 1/4] - Table 14.2
    },

    # Monoclinic systems (from Table 14.1)
    "monoclinic_simple": {
        "GAMMA": [0.0, 0.0, 0.0],
        "A": [0.5, -0.5, 0.0],   # [1/2, -1/2, 0] - Table 14.1
        "B": [0.5, 0.0, 0.0],    # [1/2, 0, 0] - Table 14.1
        "C": [0.0, 0.5, 0.5],    # [0, 1/2, 1/2] - Table 14.1
        "D": [0.5, 0.0, 0.5],    # [1/2, 0, 1/2] - Table 14.1
        "E": [0.5, -0.5, 0.5],   # [1/2, -1/2, 1/2] - Table 14.1
        "Y": [0.0, 0.5, 0.0],    # [0, 1/2, 0] - Table 14.1
        "Z": [0.0, 0.0, 0.5],    # [0, 0, 1/2] - Table 14.1
    },
    "monoclinic_ac": {
        "GAMMA": [0.0, 0.0, 0.0],
        "A": [0.5, 0.0, 0.0],    # [1/2, 0, 0] - Table 14.1
        "Y": [0.0, 0.5, 0.5],    # [0, 1/2, 1/2] - Table 14.1
        "M": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2] - Table 14.1
    },

    # Triclinic system (from Table 14.2)
    "triclinic": {
        "GAMMA": [0.0, 0.0, 0.0],
        "V": [0.5, 0.5, 0.0],    # [1/2, 1/2, 0]
        "Y": [0.0, 0.5, 0.0],    # [0, 1/2, 0]
        "Z": [0.0, 0.0, 0.5],    # [0, 0, 1/2]
        "T": [0.0, 0.5, 0.5],    # [0, 1/2, 1/2]
        "R": [0.5, 0.5, 0.5],    # [1/2, 1/2, 1/2]
        "X": [0.5, 0.0, 0.0],    # [1/2, 0, 0]
        "U": [0.5, 0.0, 0.5],    # [1/2, 0, 1/2]
    },

    # Rhombohedral (R lattice) (from Table 14.1)
    "rhombohedral": {
        "GAMMA": [0.0, 0.0, 0.0],
        "T": [0.5, 0.5, -0.5],   # [1/2, 1/2, -1/2] - Table 14.1
        "F": [0.0, 0.5, 0.5],    # [0, 1/2, 1/2] - Table 14.1
        "L": [0.0, 0.0, 0.5],    # [0, 0, 1/2] - Table 14.1
    },
}


# CRYSTAL23 valid k-point labels from Tables 14.1 and 14.2
CRYSTAL23_VALID_LABELS = {
    # P Cubic (Table 14.1)
    "cubic_simple": {"M", "R", "X"},
    # FC Cubic (Table 14.1)
    "cubic_fc": {"X", "L", "W"},
    # BC Cubic (Table 14.1)
    "cubic_bc": {"H", "P", "N"},
    # Hexagonal or P Trigonal (Table 14.1)
    "hexagonal": {"M", "K", "A", "L", "H"},
    # Rhombohedral (R Trigonal) (Table 14.1)
    "rhombohedral": {"T", "F", "L"},
    # P Monoclinic (Table 14.1)
    "monoclinic_simple": {"A", "B", "C", "D", "E", "Y", "Z"},
    # AC Monoclinic (Table 14.1)
    "monoclinic_ac": {"A", "Y", "M"},
    # P Orthorhombic (Table 14.2)
    "orthorhombic_simple": {"S", "T", "U", "R", "X", "Y", "Z"},
    # FC Orthorhombic (Table 14.2)
    "orthorhombic_fc": {"Z", "Y", "T"},
    # AC Orthorhombic (Table 14.2)
    "orthorhombic_ab": {"S", "T", "R", "Y", "Z"},
    # BC Orthorhombic (Table 14.2)
    "orthorhombic_bc": {"S", "T", "R", "X", "W"},
    # P Tetragonal (Table 14.2)
    "tetragonal_simple": {"M", "R", "A", "X", "Z"},
    # BC Tetragonal (Table 14.2)
    "tetragonal_bc": {"M", "P", "X"},
    # Triclinic has no entry in Tables 14.1/14.2: CRYSTAL23 stops a P-1
    # label deck with "BANDE **** K-POINTS NOT CODIFIED", so its path
    # (KPOINT_COORDINATES["triclinic"]) is written as coordinates.
}


def validate_kpoint_labels_for_crystal23(labels: List[str], space_group: int, lattice_type: str) -> Tuple[bool, List[str]]:
    """
    Validate if all k-point labels are supported by CRYSTAL23. If any are invalid,
    convert the entire path to coordinates (CRYSTAL doesn't allow mixing).

    Args:
        labels: List of k-point labels
        space_group: Space group number
        lattice_type: Lattice centering type

    Returns:
        Tuple of (all_valid, validated_path) where:
        - all_valid: True if all labels are valid, False if coordinates were used
        - validated_path: Either original labels or all coordinates
    """
    crystal_system = get_crystal_system_from_space_group(space_group, lattice_type)

    if crystal_system not in KPOINT_COORDINATES:
        print(f"Warning: Crystal system '{crystal_system}' coordinates not available")
        return True, labels

    # Check if all labels (except | and GAMMA) are valid
    # Note: "G" kept for backwards compatibility with old configs.
    # A lattice with no Table 14.1/14.2 entry (triclinic) has no valid
    # label but Gamma.
    valid = CRYSTAL23_VALID_LABELS.get(crystal_system, set())
    all_valid = True
    invalid_labels = []

    for label in labels:
        if label in ["|", "G", "GAMMA"]:
            continue  # Skip discontinuity markers and Gamma (both old "G" and new "GAMMA")

        if label not in valid:
            all_valid = False
            invalid_labels.append(label)

    if all_valid:
        return True, labels

    # If any label is invalid, convert ALL to coordinates
    print(f"Warning: Invalid CRYSTAL23 k-point labels found: {invalid_labels}")
    print(f"Converting entire path to coordinates for {crystal_system}")

    kpoint_dict = KPOINT_COORDINATES[crystal_system]
    coordinate_path = []

    for label in labels:
        if label == "|":
            coordinate_path.append(label)
        elif label in kpoint_dict:
            coords = kpoint_dict[label]
            coord_str = f"{coords[0]:.6f} {coords[1]:.6f} {coords[2]:.6f}"
            coordinate_path.append(coord_str)
        else:
            print(f"Error: K-point label '{label}' not found in coordinate dictionary")
            # Use origin as fallback
            coordinate_path.append("0.000000 0.000000 0.000000")

    return False, coordinate_path


def get_crystal_system_from_space_group(space_group: int, lattice_type: str = "P") -> str:
    """Determine crystal system and lattice centering from space group number."""
    
    if 1 <= space_group <= 2:
        return "triclinic"
    elif 3 <= space_group <= 15:
        # Monoclinic - check for special centering
        if lattice_type in ["A", "C"]:
            return "monoclinic_ac"
        else:
            return "monoclinic_simple"
    elif 16 <= space_group <= 74:
        # Orthorhombic - check centering
        if lattice_type == "F":
            return "orthorhombic_fc"
        elif lattice_type in ["A", "B", "C"]:
            # All base-centered lattices use the AB table; the old map sent
            # "C" to the body-centered table and "I" to simple, giving every
            # C-centered (Cmcm...) and I-centered orthorhombic the wrong
            # k-point coordinates
            return "orthorhombic_ab"
        elif lattice_type == "I":
            return "orthorhombic_bc"
        else:
            return "orthorhombic_simple"
    elif 75 <= space_group <= 142:
        # Tetragonal
        if lattice_type in ["I", "B"]:
            return "tetragonal_bc"
        else:
            return "tetragonal_simple"
    elif 143 <= space_group <= 194:
        # Hexagonal/Trigonal
        if lattice_type == "R":
            return "rhombohedral"
        else:
            return "hexagonal"
    elif 195 <= space_group <= 230:
        # Cubic
        if lattice_type == "F":
            return "cubic_fc"
        elif lattice_type in ["I", "B"]:
            return "cubic_bc"
        else:
            return "cubic_simple"
    else:
        # Default to triclinic
        return "triclinic"


def get_band_path_from_symmetry(space_group: int, lattice_type: str = "P") -> List[str]:
    """Get appropriate band path based on space group and lattice type."""
    
    crystal_system = get_crystal_system_from_space_group(space_group, lattice_type)
    
    # Return the appropriate path, defaulting to cubic simple if not found
    return BAND_PATHS.get(crystal_system, ["GAMMA", "X", "M", "GAMMA", "R"])


def get_kpoint_coordinates_from_labels(labels: List[str], space_group: int, lattice_type: str) -> List[List[float]]:
    """Convert high-symmetry labels to k-point coordinates based on crystal system."""
    
    # Determine crystal system from space group
    crystal_system = get_crystal_system_from_space_group(space_group, lattice_type)
    
    # Get appropriate k-point dictionary
    if crystal_system in KPOINT_COORDINATES:
        kpoint_dict = KPOINT_COORDINATES[crystal_system]
    else:
        print(f"\nWarning: K-point coordinates not defined for crystal system '{crystal_system}'")
        print("Please use manual k-point entry (option 4) instead.")
        return []
    
    # Convert label pairs to coordinate segments
    segments = []
    for i in range(len(labels) - 1):
        start_label = labels[i]
        end_label = labels[i + 1]
        
        if start_label in kpoint_dict and end_label in kpoint_dict:
            start = kpoint_dict[start_label]
            end = kpoint_dict[end_label]
            segments.append(start + end)
        else:
            # For unknown labels, warn user
            print(f"\nWarning: Unknown k-point label '{start_label}' or '{end_label}' for {crystal_system}")
            print("Please use manual k-point entry (option 4) instead.")
            return []
    
    return segments


def get_literature_path_labels(space_group: int, lattice_type: str) -> List[str]:
    """Get literature k-path labels based on crystal system.
    
    Based on Setyawan & Curtarolo, Computational Materials Science 49, 299 (2010)
    """
    crystal_system = get_crystal_system_from_space_group(space_group, lattice_type)
    
    # Define comprehensive paths from literature
    literature_paths = {
        "cubic_simple": ["GAMMA", "X", "M", "GAMMA", "R", "X", "M", "R"],
        "cubic_fc": ["GAMMA", "X", "W", "K", "GAMMA", "L", "U", "W", "L", "K", "U", "X"],
        "cubic_bc": ["GAMMA", "H", "N", "GAMMA", "P", "H", "P", "N"],
        "hexagonal": ["GAMMA", "M", "K", "GAMMA", "A", "L", "H", "A", "L", "M", "K", "H"],
        "tetragonal_simple": ["GAMMA", "X", "M", "GAMMA", "Z", "R", "A", "Z", "X", "R", "M", "A"],
        "tetragonal_bc": ["GAMMA", "X", "M", "GAMMA", "Z", "P", "N", "Z", "M", "X", "P"],
        "orthorhombic_simple": ["GAMMA", "X", "S", "Y", "GAMMA", "Z", "U", "R", "T", "Z", "Y", "T", "U", "X", "S", "R"],
        "orthorhombic_fc": ["GAMMA", "Y", "T", "Z", "GAMMA", "X", "S", "R", "U", "X", "T", "Y", "S", "U", "Z", "R"],
        "orthorhombic_ab": ["GAMMA", "X", "S", "R", "GAMMA", "T", "Y", "Z", "GAMMA"],
        "orthorhombic_bc": ["GAMMA", "X", "S", "R", "GAMMA", "T", "W", "Z", "GAMMA", "Y"],
        "monoclinic_simple": ["GAMMA", "Y", "A", "B", "GAMMA", "C", "D", "E", "Z"],
        "monoclinic_ac": ["GAMMA", "A", "Y", "M", "GAMMA", "C", "D", "E", "Z"],
        "triclinic": ["X", "GAMMA", "Y", "L", "GAMMA", "Z", "N", "GAMMA", "M", "R", "GAMMA"],
        "rhombohedral": ["GAMMA", "L", "B", "B1", "Z", "GAMMA", "X", "Q", "F", "P1", "Z", "L", "P"]
    }

    # Get path for this system, default to standard path if not found
    return literature_paths.get(crystal_system, get_band_path_from_symmetry(space_group, lattice_type))


def get_literature_kpath_vectors(space_group: int, lattice_type: str) -> List[List[float]]:
    """Get comprehensive literature k-paths using vectors for all points.
    
    Based on Setyawan & Curtarolo, Computational Materials Science 49, 299 (2010)
    These paths include points not in CRYSTAL's label tables.
    """
    
    # Literature k-point coordinates (including non-CRYSTAL points)
    # These are system-specific and will be added based on crystal system
    lit_kpoints = {}
    
    # Get crystal system
    crystal_system = get_crystal_system_from_space_group(space_group, lattice_type)
    
    # Get base k-points
    if crystal_system in KPOINT_COORDINATES:
        all_kpoints = KPOINT_COORDINATES[crystal_system].copy()
    else:
        all_kpoints = {}
    
    # Add system-specific literature k-points
    if crystal_system == "cubic_fc":
        lit_kpoints = {
            "K": [3/8, 3/8, 3/4],
            "U": [5/8, 1/4, 5/8],
        }
    elif crystal_system == "triclinic":
        # For triclinic, add missing points from literature
        lit_kpoints = {
            "L": [0.5, 0.0, 0.0],    # Same as X
            "M": [0.0, 0.5, 0.5],    # Same as T  
            "N": [0.5, 0.5, 0.0],    # Same as V
        }
    elif crystal_system == "rhombohedral":
        lit_kpoints = {
            "L": [0.5, 0.0, 0.0],
            "B": [0.5, 0.5, 0.0],
            "B1": [0.0, 0.5, 0.5],
            "F": [0.5, 0.5, 0.5],
            "P": [0.75, 0.25, 0.75],
            "P1": [0.25, 0.25, 0.25],
            "Q": [0.75, 0.25, 0.0],
        }
    elif crystal_system in ["tetragonal_bc", "tetragonal_simple"]:
        lit_kpoints = {
            "N": [0.0, 0.5, 0.0],
            "S": [0.5, 0.5, 0.0],
            "S0": [0.5 + 0.25, 0.25, 0.0],  # ζ, ζ, 0 point
            "Z": [0.5, 0.5, 0.5],
        }
    
    # Add literature-specific points
    all_kpoints.update(lit_kpoints)
    
    # Define comprehensive paths from literature
    literature_paths = {
        "cubic_simple": ["GAMMA", "X", "M", "GAMMA", "R", "X", "M", "R"],
        "cubic_fc": ["GAMMA", "X", "W", "K", "GAMMA", "L", "U", "W", "L", "K", "U", "X"],
        "cubic_bc": ["GAMMA", "H", "N", "GAMMA", "P", "H", "P", "N"],
        "hexagonal": ["GAMMA", "M", "K", "GAMMA", "A", "L", "H", "A", "L", "M", "K", "H"],
        "tetragonal_simple": ["GAMMA", "X", "M", "GAMMA", "Z", "R", "A", "Z", "X", "R", "M", "A"],
        "tetragonal_bc": ["GAMMA", "X", "M", "GAMMA", "Z", "P", "N", "Z", "M", "X", "P"],
        "orthorhombic_simple": ["GAMMA", "X", "S", "Y", "GAMMA", "Z", "U", "R", "T", "Z", "Y", "T", "U", "X", "S", "R"],
        "orthorhombic_fc": ["GAMMA", "Y", "T", "Z", "GAMMA", "X", "S", "R", "U", "X", "T", "Y", "S", "U", "Z", "R"],
        "orthorhombic_ab": ["GAMMA", "X", "S", "R", "GAMMA", "T", "Y", "Z", "GAMMA"],
        "orthorhombic_bc": ["GAMMA", "X", "S", "R", "GAMMA", "T", "W", "Z", "GAMMA", "Y"],
        "monoclinic_simple": ["GAMMA", "Y", "A", "B", "GAMMA", "C", "D", "E", "Z"],
        "monoclinic_ac": ["GAMMA", "A", "Y", "M", "GAMMA", "C", "D", "E", "Z"],
        "triclinic": ["X", "GAMMA", "Y", "L", "GAMMA", "Z", "N", "GAMMA", "M", "R", "GAMMA"],
        "rhombohedral": ["GAMMA", "L", "B", "B1", "Z", "GAMMA", "X", "Q", "F", "P1", "Z", "L", "P"]
    }

    # Get path for this system
    path_labels = literature_paths.get(crystal_system, ["GAMMA", "X", "M", "GAMMA"])
    
    # Convert to coordinate segments
    segments = []
    for i in range(len(path_labels) - 1):
        start_label = path_labels[i]
        end_label = path_labels[i + 1]
        
        if start_label in all_kpoints and end_label in all_kpoints:
            start = all_kpoints[start_label]
            end = all_kpoints[end_label]
            segments.append(start + end)
        else:
            # Skip segments with undefined points
            print(f"Warning: Skipping segment {start_label}-{end_label} (undefined points)")
    
    return segments


def normalize_lattice_type(lat: str) -> str:
    """Convert descriptive lattice type names to single-letter Bravais types.

    Args:
        lat: Lattice type (can be descriptive like 'cubic_bc' or single-letter like 'I')

    Returns:
        Single-letter Bravais lattice type (P, I, F, C, R, A, B)
    """
    # Mapping from descriptive names to single-letter types
    lattice_map = {
        'cubic_primitive': 'P',
        'cubic_fc': 'F',
        'cubic_bc': 'I',
        'tetragonal_simple': 'P',
        'tetragonal_bc': 'I',
        'orthorhombic_simple': 'P',
        'orthorhombic_bc': 'I',
        'orthorhombic_fc': 'F',
        'orthorhombic_ab': 'C',
        'orthorhombic_ac': 'C',
        # NOTE: 'orthorhombic_bc' is body-centered -> 'I' (defined above). A stray
        # duplicate 'orthorhombic_bc': 'C' here silently overrode it to C-centered;
        # removed. (C-centered variants are ab/ac.)
        'monoclinic_simple': 'P',
        'monoclinic_ac': 'C',
        'rhombohedral': 'R',
        'hexagonal': 'P',
        'triclinic': 'P'
    }

    # Return mapped value if it exists, otherwise assume it's already single-letter
    return lattice_map.get(lat, lat)


def get_extended_bravais(sg: int, lat: str,
                        a: float = None, b: float = None, c: float = None,
                        alpha: float = None, beta: float = None, gamma: float = None) -> str:
    """Determine extended Bravais lattice symbol from space group and lattice type.

    Enhanced version with cell parameter analysis when available.
    Based on SeeK-path methodology for comprehensive k-path determination.
    Returns symbols like aP1, aP2, cF1, etc.

    Args:
        sg: Space group number
        lat: Lattice type (can be descriptive like 'cubic_bc' or single-letter like 'I')
        a, b, c: Lattice parameters in Angstroms (optional)
        alpha, beta, gamma: Lattice angles in degrees (optional)

    Returns:
        Extended Bravais lattice symbol
    """
    # Normalize lattice type to single letter
    lat = normalize_lattice_type(lat)
    
    # Triclinic
    if sg == 1:
        return "aP2"  # Without inversion
    elif sg == 2:
        # Distinguish aP2 vs aP3 based on cell parameters if available
        if all(p is not None for p in [a, b, c, alpha, beta, gamma]):
            return determine_triclinic_variant(a, b, c, alpha, beta, gamma)
        else:
            return "aP2"  # Default
        
    # Monoclinic
    elif 3 <= sg <= 15:
        if lat == "P":
            # Could use cell parameters to refine
            if all(p is not None for p in [a, b, c, beta]):
                return determine_monoclinic_variant(sg, a, b, c, beta)
            else:
                return "mP1"
        elif lat in ["A", "C"]:
            return "mS1"
        else:
            return "mP1"
            
    # Orthorhombic
    elif 16 <= sg <= 74:
        if lat == "P":
            return "oP1"
        elif lat == "C":
            # Distinguish oS1 vs oS2 based on cell parameters
            if all(p is not None for p in [a, b, c]):
                return determine_orthorhombic_s_variant(a, b, c, sg)
            else:
                return "oS1"
        elif lat == "F":
            # Distinguish oF1 vs oF2 vs oF3 based on axis lengths
            if all(p is not None for p in [a, b, c]):
                return determine_orthorhombic_f_variant(a, b, c)
            else:
                return "oF1"
        elif lat == "I":
            # Distinguish oI1 vs oI2 vs oI3
            if all(p is not None for p in [a, b, c]):
                return determine_orthorhombic_i_variant(a, b, c)
            else:
                return "oI1"
        elif lat == "A":
            # A-centered (Amm2, Aem2, Ama2, Aea2): SeeK-path (HPKOT) takes oA1
            # for b < c and oA2 for b > c
            if b is not None and c is not None:
                return "oA1" if b < c else "oA2"
            return "oA1"
        else:
            return "oP1"
            
    # Tetragonal
    elif 75 <= sg <= 142:
        if lat == "P":
            return "tP1"
        elif lat == "I":
            # Distinguish tI1 vs tI2 based on c/a ratio
            if a is not None and c is not None:
                return determine_tetragonal_i_variant(a, c)
            else:
                return "tI1"
        else:
            return "tP1"
            
    # Trigonal/Rhombohedral
    elif 143 <= sg <= 167:
        if lat == "P":
            # SeeK-path (HPKOT): hP2 for 150, 152, 154, 156, 158, 164, 165
            # (and all of 168-194), hP1 for the other primitive trigonal groups
            return "hP2" if sg in (150, 152, 154, 156, 158, 164, 165) else "hP1"
        elif lat == "R":
            # Distinguish hR1 vs hR2 from the cell, given in hexagonal axes
            # (gamma = 120) or rhombohedral axes (alpha = beta = gamma)
            if (alpha is not None and beta is not None and gamma is not None
                    and abs(gamma - 120.0) > 1e-3
                    and abs(alpha - beta) < 1e-3 and abs(beta - gamma) < 1e-3):
                return determine_hexagonal_r_variant(a, c, alpha)
            if a is not None and c is not None:
                return determine_hexagonal_r_variant(a, c)
            else:
                return "hR1"
        else:
            return "hP1"
            
    # Hexagonal
    elif 168 <= sg <= 194:
        return "hP2"
        
    # Cubic
    elif 195 <= sg <= 230:
        # SeeK-path (HPKOT): cP1 for groups 195-206, cP2 for 207-230
        simple_cubic = "cP1" if sg <= 206 else "cP2"
        if lat == "P":
            return simple_cubic
        elif lat == "F":
            # Distinguish cF1 vs cF2 based on space group
            return determine_cubic_f_variant(sg)
        elif lat == "I":
            return determine_cubic_i_variant(sg)
        else:
            return simple_cubic
            
    # Default
    return "aP1"


# SeeK-path data for extended Bravais lattices
# Stored as fractional coordinates that will be scaled by shrink factor
seekpath_data = {
    "aP2": {
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],    # Γ → X
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],    # Y → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],    # Γ → Z
            [0.5, 0.5, 0.0, 0.0, 0.5, 0.0],    # N → Y
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.5],    # M → Z
            [0.5, 0.0, 0.0, 0.5, 0.0, 0.5],    # X → M
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0]     # R → N
        ],
        "labels": ["GAMMA", "X", "|", "Y", "GAMMA", "Z", "|", "V", "Y", "|", "U", "Z", "|", "X", "U", "|", "R", "V"]
    },
    "cF1": {
        # SeeK-path cF1 (Fm-3, Fd-3): Γ-X-U|K-Γ-L-W-X-W_2
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],      # Γ → X
            [0.5, 0.0, 0.5, 0.625, 0.25, 0.625], # X → U
            [0.375, 0.375, 0.75, 0.0, 0.0, 0.0], # K → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → L
            [0.5, 0.5, 0.5, 0.5, 0.25, 0.75],    # L → W
            [0.5, 0.25, 0.75, 0.5, 0.0, 0.5],    # W → X
            [0.5, 0.0, 0.5, 0.75, 0.25, 0.5]     # X → W₂
        ],
        "labels": ["GAMMA", "X", "U", "|", "K", "GAMMA", "L", "W", "X", "W_2"]
    },
    "cF2": {
        # SeeK-path cF2 (Fm-3m, Fm-3c, Fd-3m, Fd-3c): Γ-X-U|K-Γ-L-W-X
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],      # Γ → X
            [0.5, 0.0, 0.5, 0.625, 0.25, 0.625], # X → U
            [0.375, 0.375, 0.75, 0.0, 0.0, 0.0], # K → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → L
            [0.5, 0.5, 0.5, 0.5, 0.25, 0.75],    # L → W
            [0.5, 0.25, 0.75, 0.5, 0.0, 0.5]     # W → X
        ],
        "labels": ["GAMMA", "X", "U", "|", "K", "GAMMA", "L", "W", "X"]
    },
    "hR1": {
        # SeeK-path hR1 (R-3, R-3m, R-3c): Γ-T-H_2|H_0-L-Γ-S_0|S_2-F-Γ.
        # H and S are parametric; the values are hR1_noinv's.
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],              # Γ → T
            [0.5, 0.5, 0.5, 0.744565, 0.255435, 0.5],    # T → H₂
            [0.5, -0.255435, 0.255435, 0.5, 0.0, 0.0],   # H₀ → L
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],              # L → Γ
            [0.0, 0.0, 0.0, 0.377717, -0.377717, 0.0],   # Γ → S₀
            [0.622283, 0.0, 0.377717, 0.5, 0.0, 0.5],    # S₂ → F
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0]               # F → Γ
        ],
        "labels": ["GAMMA", "T", "H_2", "|", "H_0", "L", "GAMMA", "S_0", "|", "S_2", "F", "GAMMA"]
    },
    "hR2": {
        # SeeK-path hR2: Γ-L-T-P_0|P_2-Γ-F. P is parametric; the values are
        # hR2_noinv's.
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],              # Γ → L
            [0.5, 0.0, 0.0, 0.5, -0.5, 0.5],             # L → T
            [0.5, -0.5, 0.5, 0.302174, -0.697826, 0.302174], # T → P₀
            [0.302174, 0.302174, 0.302174, 0.0, 0.0, 0.0], # P₂ → Γ
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.0]              # Γ → F
        ],
        "labels": ["GAMMA", "L", "T", "P_0", "|", "P_2", "GAMMA", "F"]
    },
    "aP1": {
        # Default fallback when no other lattice is recognized (never chosen
        # for a triclinic group, which is aP2 or aP3)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],    # Γ → X
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],    # Y → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],    # Γ → Z
            [0.5, 0.5, 0.5, 0.0, 0.0, 0.0],    # R → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],    # Γ → T
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],    # U → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0]     # Γ → V
        ],
        "labels": ["GAMMA", "X", "|", "Y", "GAMMA", "Z", "|", "R", "GAMMA", "T", "|", "U", "GAMMA", "V"]
    },
    "mS1": {
        # Monoclinic C-centered with inversion (SeeK-path mC1, with time
        # reversal: no primed copy). Cc is mS1_noinv.
        "segments": [
            [0.0, 0.0, 0.0, 0.386966, 0.386966, 0.0],     # Γ → C (scaled)
            [-0.386966, 0.613034, 0.0, -0.5, 0.5, 0.0],   # C₂ → Y₂
            [-0.5, 0.5, 0.0, 0.0, 0.0, 0.0],              # Y₂ → Γ
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.5],              # Γ → M₂
            [-0.5, 0.5, 0.5, -0.366050, 0.633950, 0.5],   # M₂ → D
            [0.366050, 0.366050, 0.5, 0.0, 0.0, 0.5],     # D₂ → A
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],               # A → Γ
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],               # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0]                # Γ → V₂
        ],
        "labels": ["GAMMA", "C", "|", "C_2", "Y_2", "GAMMA", "M_2", "D", "|", "D_2", "A", "GAMMA", "|", "L_2", "GAMMA", "V_2"]
    },
    "oS1": {
        # Orthorhombic C-centered with inversion (SeeK-path oC1, with time
        # reversal: no primed copy). Cmc2_1 and the like are oS1_noinv.
        "segments": [
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.0],             # Γ → Y
            [-0.5, 0.5, 0.0, -0.281380, 0.718620, 0.0],  # Y → C₀
            [0.281380, 0.281380, 0.0, 0.0, 0.0, 0.0],    # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, 0.281380, 0.281380, 0.5],    # Z → A₀
            [-0.281380, 0.718620, 0.5, -0.5, 0.5, 0.5],  # E₀ → T
            [-0.5, 0.5, 0.5, -0.5, 0.5, 0.0],            # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, -0.5, 0.5, 0.5]              # Z → T
        ],
        "labels": ["GAMMA", "Y", "C_0", "|", "SIGMA_0", "GAMMA", "Z", "A_0", "|", "E_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T"]
    },
    "aP3": {
        # Triclinic primitive with inversion (P-1)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],      # Y → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → Z
            [-0.5, -0.5, 0.5, 0.0, 0.0, 0.0],    # R₂ → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.5],     # Γ → T₂
            [-0.5, 0.0, 0.5, 0.0, 0.0, 0.0],     # U₂ → Γ
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.0]      # Γ → V₂
        ],
        "labels": ["GAMMA", "X", "|", "Y", "GAMMA", "Z", "|", "R_2", "GAMMA", "T_2", "|", "U_2", "GAMMA", "V_2"]
    },
    
    # Cubic lattices
    "cP1": {
        # Cubic primitive with inversion (Pm-3)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.5, 0.5, 0.0],      # X → M
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],      # M → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → R
            [0.5, 0.5, 0.5, 0.0, 0.5, 0.0],      # R → X
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0],      # R → M
            [0.5, 0.5, 0.0, 0.5, 0.0, 0.0]       # M → X₁
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "R", "X", "|", "R", "M", "|", "M", "X_1"]
    },
    "cP2": {
        # Cubic primitive with inversion (Pm-3m)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.5, 0.5, 0.0],      # X → M
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],      # M → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → R
            [0.5, 0.5, 0.5, 0.0, 0.5, 0.0],      # R → X
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0]       # R → M
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "R", "X", "|", "R", "M"]
    },
    "cI1": {
        # Cubic body-centered with inversion (Im-3m)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.5],     # Γ → H
            [0.5, -0.5, 0.5, 0.0, 0.0, 0.5],     # H → N
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],      # N → Γ
            [0.0, 0.0, 0.0, 0.25, 0.25, 0.25],   # Γ → P
            [0.25, 0.25, 0.25, 0.5, -0.5, 0.5],  # P → H
            [0.25, 0.25, 0.25, 0.0, 0.0, 0.5]    # P → N
        ],
        "labels": ["GAMMA", "H", "N", "GAMMA", "P", "H", "|", "P", "N"]
    },
    
    # Hexagonal lattices
    "hP1": {
        # Hexagonal primitive with inversion (P-31m)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → M
            [0.5, 0.0, 0.0, 0.3333333333333333, 0.3333333333333333, 0.0], # M → K
            [0.3333333333333333, 0.3333333333333333, 0.0, 0.0, 0.0, 0.0], # K → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → A
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.5],      # A → L
            [0.5, 0.0, 0.5, 0.3333333333333333, 0.3333333333333333, 0.5], # L → H
            [0.3333333333333333, 0.3333333333333333, 0.5, 0.0, 0.0, 0.5], # H → A
            [0.5, 0.0, 0.5, 0.5, 0.0, 0.0],      # L → M
            [0.3333333333333333, 0.3333333333333333, 0.5, 0.3333333333333333, 0.3333333333333333, 0.0], # H → K
            [0.3333333333333333, 0.3333333333333333, 0.0, 0.3333333333333333, 0.3333333333333333, -0.5] # K → H₂
        ],
        "labels": ["GAMMA", "M", "K", "GAMMA", "A", "L", "H", "A", "|", "L", "M", "|", "H", "K", "|", "K", "H_2"]
    },
    "hP2": {
        # Hexagonal primitive with inversion (P6/mmm)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → M
            [0.5, 0.0, 0.0, 0.3333333333333333, 0.3333333333333333, 0.0], # M → K
            [0.3333333333333333, 0.3333333333333333, 0.0, 0.0, 0.0, 0.0], # K → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → A
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.5],      # A → L
            [0.5, 0.0, 0.5, 0.3333333333333333, 0.3333333333333333, 0.5], # L → H
            [0.3333333333333333, 0.3333333333333333, 0.5, 0.0, 0.0, 0.5], # H → A
            [0.5, 0.0, 0.5, 0.5, 0.0, 0.0],      # L → M
            [0.3333333333333333, 0.3333333333333333, 0.5, 0.3333333333333333, 0.3333333333333333, 0.0] # H → K
        ],
        "labels": ["GAMMA", "M", "K", "GAMMA", "A", "L", "H", "A", "|", "L", "M", "|", "H", "K"]
    },
    
    # Monoclinic lattices
    "mP1": {
        # Monoclinic primitive with inversion (P2_1/m)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → Z
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],      # Z → D
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],      # D → B
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],      # B → Γ
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.5],     # Γ → A
            [-0.5, 0.0, 0.5, -0.5, 0.5, 0.5],    # A → E
            [-0.5, 0.5, 0.5, 0.0, 0.5, 0.0],     # E → Z
            [0.0, 0.5, 0.0, -0.5, 0.5, 0.0],     # Z → C₂
            [-0.5, 0.5, 0.0, -0.5, 0.0, 0.0],    # C₂ → Y₂
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0]      # Y₂ → Γ
        ],
        "labels": ["GAMMA", "Z", "D", "B", "GAMMA", "A", "E", "Z", "C_2", "Y_2", "GAMMA"]
    },
    
    # Orthorhombic lattices
    "oP1": {
        # Orthorhombic primitive with inversion (Pmmm)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → X
            [0.5, 0.0, 0.0, 0.5, 0.5, 0.0],      # X → S
            [0.5, 0.5, 0.0, 0.0, 0.5, 0.0],      # S → Y
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],      # Y → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → Z
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.5],      # Z → U
            [0.5, 0.0, 0.5, 0.5, 0.5, 0.5],      # U → R
            [0.5, 0.5, 0.5, 0.0, 0.5, 0.5],      # R → T
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],      # T → Z
            [0.5, 0.0, 0.0, 0.5, 0.0, 0.5],      # X → U
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],      # Y → T
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.5]       # S → R
        ],
        "labels": ["GAMMA", "X", "S", "Y", "GAMMA", "Z", "U", "R", "T", "Z", "|", "X", "U", "|", "Y", "T", "|", "S", "R"]
    },
    
    # Tetragonal lattices (already present but adding tP1)
    "tP1": {
        # Tetragonal primitive with inversion (P4/mmm)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.5, 0.5, 0.0],      # X → M
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],      # M → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → Z
            [0.0, 0.0, 0.5, 0.0, 0.5, 0.5],      # Z → R
            [0.0, 0.5, 0.5, 0.5, 0.5, 0.5],      # R → A
            [0.5, 0.5, 0.5, 0.0, 0.0, 0.5],      # A → Z
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],      # X → R
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.5]       # M → A
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "Z", "R", "A", "Z", "|", "X", "R", "|", "M", "A"]
    },
    "tI1": {
        # Tetragonal body-centered with inversion (I4/m)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],           # Γ → X
            [0.0, 0.0, 0.5, -0.5, 0.5, 0.5],          # X → M
            [-0.5, 0.5, 0.5, 0.0, 0.0, 0.0],         # M → Γ
            [0.0, 0.0, 0.0, 0.341718, 0.341718, -0.341718],  # Γ → Z (413/1206)
            [-0.341718, 0.656515, 0.341718, -0.5, 0.5, 0.5], # Z₀ → M (scaled)
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25],       # X → P
            [0.25, 0.25, 0.25, 0.0, 0.5, 0.0],       # P → N
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0]           # N → Γ
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "Z", "|", "Z_0", "M", "|", "X", "P", "N", "GAMMA"]
    },
    "tI2": {
        # Tetragonal body-centered with inversion (I4/mmm)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],          # Γ → X
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25],       # X → P
            [0.25, 0.25, 0.25, 0.0, 0.5, 0.0],       # P → N
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],          # N → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, -0.5],         # Γ → M
            [0.5, 0.5, -0.5, 0.392039, 0.6064425, -0.392039], # M → S (scaled)
            [-0.392039, 0.392039, 0.392039, 0.0, 0.0, 0.0], # S₀ → Γ
            [0.0, 0.0, 0.5, -0.284637, 0.284637, 0.5], # X → R (scaled)
            [0.5, 0.5, -0.284637, 0.5, 0.5, -0.5]     # G → M
        ],
        "labels": ["GAMMA", "X", "P", "N", "GAMMA", "M", "S", "|", "S_0", "GAMMA", "|", "X", "R", "|", "G", "M"]
    },
    
    # Monoclinic C-centered lattices
    "mC1": {
        # Base-centered monoclinic with inversion (C2/c)
        "segments": [
            [0.0, 0.0, 0.0, 0.388212, 0.388212, 0.0],     # Γ → C (scaled 102700/264680)
            [-0.388212, 0.612109, 0.0, -0.5, 0.5, 0.0],   # C₂ → Y₂
            [-0.5, 0.5, 0.0, 0.0, 0.0, 0.0],              # Y₂ → Γ
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.5],              # Γ → M₂
            [-0.5, 0.5, 0.5, -0.367305, 0.632695, 0.5],   # M₂ → D (scaled)
            [0.367305, 0.367305, 0.5, 0.0, 0.0, 0.5],     # D₂ → A
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],               # A → Γ
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],               # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0]                # Γ → V₂
        ],
        "labels": ["GAMMA", "C", "C_2", "Y_2", "GAMMA", "M_2", "D", "D_2", "A", "GAMMA", "|", "L_2", "GAMMA", "|", "GAMMA", "V_2"]
    },
    "mC2": {
        # Base-centered monoclinic with inversion (C2/c)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],      # Γ → Y
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.5],      # Y → M
            [0.5, 0.5, 0.5, 0.0, 0.0, 0.5],      # M → A
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],      # A → Γ
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],      # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0]       # Γ → V₂
        ],
        "labels": ["GAMMA", "Y", "M", "A", "GAMMA", "|", "L_2", "GAMMA", "|", "GAMMA", "V_2"]
    },
    "mC3": {
        # Base-centered monoclinic with inversion (C2/m)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → A
            [0.0, 0.0, 0.5, 0.410211, 0.410211, 0.5],    # A → I₂ (scaled 233/568)
            [-0.410211, 0.589789, 0.5, -0.5, 0.5, 0.5],  # I → M₂
            [-0.5, 0.5, 0.5, 0.0, 0.0, 0.0],             # M₂ → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],              # Γ → Y
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],              # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0]               # Γ → V₂
        ],
        "labels": ["GAMMA", "A", "I_2", "I", "M_2", "GAMMA", "Y", "|", "L_2", "GAMMA", "|", "GAMMA", "V_2"]
    },
    
    # Orthorhombic C-centered lattices
    "oC1": {
        # Base-centered orthorhombic with inversion (Cmmm)
        "segments": [
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.0],             # Γ → Y
            [-0.5, 0.5, 0.0, -0.446177, 0.553823, 0.0],  # Y → C₀ (scaled 572/1282)
            [0.446177, 0.446177, 0.0, 0.0, 0.0, 0.0],    # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, 0.446177, 0.446177, 0.5],    # Z → A₀
            [-0.446177, 0.553823, 0.5, -0.5, 0.5, 0.5],  # E₀ → T
            [-0.5, 0.5, 0.5, -0.5, 0.5, 0.0],            # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, -0.5, 0.5, 0.5]              # Z → T
        ],
        "labels": ["GAMMA", "Y", "C_0", "SIGMA_0", "GAMMA", "Z", "A_0", "E_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T"]
    },
    "oC2": {
        # Base-centered orthorhombic with inversion (Cmcm)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],              # Γ → Y
            [0.5, 0.5, 0.0, 0.353413, 0.646587, 0.0],    # Y → F₀ (scaled 238/674)
            [-0.353413, 0.353413, 0.0, 0.0, 0.0, 0.0],   # Δ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, -0.353413, 0.353413, 0.5],   # Z → B₀
            [0.353413, 0.646587, 0.5, 0.5, 0.5, 0.5],    # G₀ → T
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0],              # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, 0.5, 0.5, 0.5]               # Z → T
        ],
        "labels": ["GAMMA", "Y", "F_0", "|", "DELTA_0", "GAMMA", "Z", "B_0", "|", "G_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T"]
    },
    
    # Orthorhombic I-centered lattices
    "oI1": {
        # Body-centered orthorhombic with inversion (Immm)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, -0.5],             # Γ → X
            [0.5, 0.5, -0.5, 0.322277, 0.677723, -0.322277], # X → F₂ (scaled 58984/183012)
            [-0.322277, 0.322277, 0.322277, 0.0, 0.0, 0.0], # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.463622, -0.463622, 0.463622], # Γ → Y₀ (scaled 84862/183012)
            [0.536378, 0.463622, -0.463622, 0.5, 0.5, -0.5], # U₀ → X
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → R
            [0.0, 0.5, 0.0, 0.25, 0.25, 0.25],           # R → W
            [0.25, 0.25, 0.25, 0.5, 0.0, 0.0],           # W → S
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],              # S → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → T
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25]            # T → W
        ],
        "labels": ["GAMMA", "X", "F_2", "|", "SIGMA_0", "GAMMA", "Y_0", "|", "U_0", "X", "|", "GAMMA", "R", "W", "S", "GAMMA", "T", "W"]
    },
    "oI3": {
        # Body-centered orthorhombic with inversion (Imma)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.5],             # Γ → X
            [0.5, -0.5, 0.5, 0.345870, -0.345870, 0.654130], # X → F₀ (scaled 939275/2716140)
            [-0.345870, 0.345870, 0.345870, 0.0, 0.0, 0.0], # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.482915, 0.482915, -0.482915], # Γ → Λ₀ (scaled 1311379/2716140)
            [0.517085, -0.482915, 0.482915, 0.5, -0.5, 0.5], # G₀ → X
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → R
            [0.0, 0.5, 0.0, 0.25, 0.25, 0.25],           # R → W
            [0.25, 0.25, 0.25, 0.5, 0.0, 0.0],           # W → S
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],              # S → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → T
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25]            # T → W
        ],
        "labels": ["GAMMA", "X", "F_0", "SIGMA_0", "GAMMA", "LAMBDA_0", "G_0", "X", "|", "GAMMA", "R", "W", "S", "GAMMA", "T", "W"]
    },
    
    # Orthorhombic F-centered lattices (simplified with fractional coordinates)
    "oF1": {
        # Face-centered orthorhombic with inversion (Fmmm)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],              # Γ → Y
            [0.5, 0.0, 0.5, 1.0, 0.5, 0.5],              # Y → T
            [1.0, 0.5, 0.5, 0.5, 0.5, 0.0],              # T → Z
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],              # Z → Γ
            [0.0, 0.0, 0.0, 0.0, 0.3, 0.3],              # Γ → Σ₀
            [1.0, 0.7, 0.7, 1.0, 0.5, 0.5],              # U₀ → T
            [0.5, 0.0, 0.5, 0.5, 0.228633, 0.728633],    # Y → C₀
            [0.5, 0.771367, 0.271367, 0.5, 0.5, 0.0],    # A₀ → Z
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5]               # Γ → L
        ],
        "labels": ["GAMMA", "Y", "T", "Z", "GAMMA", "SIGMA_0", "|", "U_0", "T", "|", "Y", "C_0", "|", "A_0", "Z", "|", "GAMMA", "L"]
    },
    "oF3": {
        # Face-centered orthorhombic with inversion (Fmmm)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],              # Γ → Y
            [0.5, 0.0, 0.5, 0.5, 0.241963, 0.741963],    # Y → C₀
            [0.5, 0.758037, 0.258037, 0.5, 0.5, 0.0],    # A₀ → Z
            [0.5, 0.5, 0.0, 0.782831, 0.5, 0.282831],    # Z → B₀
            [0.217169, 0.5, 0.717169, 0.0, 0.5, 0.5],    # D₀ → T
            [0.0, 0.5, 0.5, 0.224916, 0.724916, 0.5],    # T → G₀
            [0.775084, 0.275084, 0.5, 0.5, 0.0, 0.5],    # H₀ → Y
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],              # T → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],              # Γ → Z
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5]               # Γ → L
        ],
        "labels": ["GAMMA", "Y", "C_0", "|", "A_0", "Z", "B_0", "|", "D_0", "T", "G_0", "|", "H_0", "Y", "|", "T", "GAMMA", "Z", "|", "GAMMA", "L"]
    },
    
    # Without inversion symmetry entries (selected examples) - using shrink factor scaling
    "mS1_noinv": {
        # Monoclinic base-centered without inversion (Cc)
        "segments": [
            [0.0, 0.0, 0.0, 0.386966, 0.386966, 0.0],     # Γ → C (scaled)
            [-0.386966, 0.613034, 0.0, -0.5, 0.5, 0.0],   # C₂ → Y₂
            [-0.5, 0.5, 0.0, 0.0, 0.0, 0.0],              # Y₂ → Γ
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.5],              # Γ → M₂
            [-0.5, 0.5, 0.5, -0.366050, 0.633950, 0.5],   # M₂ → D
            [0.366050, 0.366050, 0.5, 0.0, 0.0, 0.5],     # D₂ → A
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],               # A → Γ
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],               # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],               # Γ → V₂
            [0.0, 0.0, 0.0, -0.386966, -0.386966, 0.0],   # Γ → C'
            [0.386966, -0.613034, 0.0, 0.5, -0.5, 0.0],   # C₂' → Y₂'
            [0.5, -0.5, 0.0, 0.0, 0.0, 0.0],              # Y₂' → Γ
            [0.0, 0.0, 0.0, 0.5, -0.5, -0.5],             # Γ → M₂'
            [0.5, -0.5, -0.5, 0.366050, -0.633950, -0.5], # M₂' → D'
            [-0.366050, -0.366050, -0.5, 0.0, 0.0, -0.5], # D₂' → A'
            [0.0, 0.0, -0.5, 0.0, 0.0, 0.0],              # A' → Γ
            [0.0, -0.5, -0.5, 0.0, 0.0, 0.0],             # L₂' → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0]               # Γ → V₂'
        ],
        "labels": ["GAMMA", "C", "|", "C_2", "Y_2", "GAMMA", "M_2", "D", "|", "D_2", "A", "GAMMA", "|", "L_2", "GAMMA", "V_2", "|", "GAMMA", "C'", "|", "C_2'", "Y_2'", "GAMMA", "M_2'", "D'", "|", "D_2'", "A'", "GAMMA", "|", "L_2'", "GAMMA", "V_2'"]
    },
    "oS1_noinv": {
        # Orthorhombic base-centered without inversion (Cmc2_1)
        "segments": [
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.0],             # Γ → Y
            [-0.5, 0.5, 0.0, -0.281380, 0.718620, 0.0],  # Y → C₀
            [0.281380, 0.281380, 0.0, 0.0, 0.0, 0.0],    # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, 0.281380, 0.281380, 0.5],    # Z → A₀
            [-0.281380, 0.718620, 0.5, -0.5, 0.5, 0.5],  # E₀ → T
            [-0.5, 0.5, 0.5, -0.5, 0.5, 0.0],            # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, -0.5, 0.5, 0.5],             # Z → T
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.0],             # Γ → Y'
            [0.5, -0.5, 0.0, 0.281380, -0.718620, 0.0],  # Y' → C₀'
            [-0.281380, -0.281380, 0.0, 0.0, 0.0, 0.0],  # Σ₀' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → Z'
            [0.0, 0.0, -0.5, -0.281380, -0.281380, -0.5], # Z' → A₀'
            [0.281380, -0.718620, -0.5, 0.5, -0.5, -0.5], # E₀' → T'
            [0.5, -0.5, -0.5, 0.5, -0.5, 0.0],           # T' → Y'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → S'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],           # S' → R'
            [0.0, -0.5, -0.5, 0.0, 0.0, -0.5],           # R' → Z'
            [0.0, 0.0, -0.5, 0.5, -0.5, -0.5]            # Z' → T'
        ],
        "labels": ["GAMMA", "Y", "C_0", "|", "SIGMA_0", "GAMMA", "Z", "A_0", "|", "E_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T", "|", "GAMMA", "Y'", "C_0'", "|", "SIGMA_0'", "GAMMA", "Z'", "A_0'", "|", "E_0'", "T'", "Y'", "|", "GAMMA", "S'", "R'", "Z'", "T'"]
    },
    "oI2": {
        # Body-centered orthorhombic without inversion (Ima2)
        "segments": [
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.5],             # Γ → X
            [-0.5, 0.5, 0.5, -0.372123, 0.372123, 0.627877], # X → U₂
            [0.372123, -0.372123, 0.372123, 0.0, 0.0, 0.0], # Y₀ → Γ
            [0.0, 0.0, 0.0, 0.376527, 0.376527, -0.376527], # Γ → Λ₀
            [-0.376527, 0.623473, 0.376527, -0.5, 0.5, 0.5], # G₂ → X
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → R
            [0.0, 0.5, 0.0, 0.25, 0.25, 0.25],           # R → W
            [0.25, 0.25, 0.25, 0.5, 0.0, 0.0],           # W → S
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],              # S → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → T
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25],           # T → W
            [0.0, 0.0, 0.0, 0.5, -0.5, -0.5],            # Γ → X'
            [0.5, -0.5, -0.5, 0.372123, -0.372123, -0.627877], # X' → U₂'
            [-0.372123, 0.372123, -0.372123, 0.0, 0.0, 0.0], # Y₀' → Γ
            [0.0, 0.0, 0.0, -0.376527, -0.376527, 0.376527], # Γ → Λ₀'
            [0.376527, -0.623473, -0.376527, 0.5, -0.5, -0.5], # G₂' → X'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → R'
            [0.0, -0.5, 0.0, -0.25, -0.25, -0.25],       # R' → W'
            [-0.25, -0.25, -0.25, -0.5, 0.0, 0.0],       # W' → S'
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],             # S' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → T'
            [0.0, 0.0, -0.5, -0.25, -0.25, -0.25]        # T' → W'
        ],
        "labels": ["GAMMA", "X", "U_2", "Y_0", "GAMMA", "LAMBDA_0", "G_2", "X", "|", "GAMMA", "R", "W", "S", "GAMMA", "T", "W", "|", "GAMMA", "X'", "U_2'", "Y_0'", "GAMMA", "LAMBDA_0'", "G_2'", "X'", "|", "GAMMA", "R'", "W'", "S'", "GAMMA", "T'", "W'"]
    },
    "oF2": {
        # Face-centered orthorhombic oF2 (SeeK-path, with time reversal: no primed copy).
        # Fdd2 and the like are oF2_noinv.
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],              # Γ → T
            [0.0, 0.5, 0.5, 0.5, 0.5, 1.0],              # T → Z
            [0.5, 0.5, 1.0, 0.5, 0.0, 0.5],              # Z → Y
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],              # Y → Γ
            [0.0, 0.0, 0.0, 0.339041, 0.339041, 0.0],    # Γ → Λ₀
            [0.660959, 0.660959, 1.0, 0.5, 0.5, 1.0],    # Q₀ → Z
            [0.0, 0.5, 0.5, 0.195580, 0.695580, 0.5],    # T → G₀
            [0.804420, 0.304420, 0.5, 0.5, 0.0, 0.5],    # H₀ → Y
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5]               # Γ → L
        ],
        "labels": ["GAMMA", "T", "Z", "Y", "GAMMA", "LAMBDA_0", "|", "Q_0", "Z", "|", "T", "G_0", "|", "H_0", "Y", "|", "GAMMA", "L"]
    },
    "oF2_noinv": {
        # Face-centered orthorhombic without inversion (Fdd2)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],              # Γ → T
            [0.0, 0.5, 0.5, 0.5, 0.5, 1.0],              # T → Z
            [0.5, 0.5, 1.0, 0.5, 0.0, 0.5],              # Z → Y
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],              # Y → Γ
            [0.0, 0.0, 0.0, 0.339041, 0.339041, 0.0],    # Γ → Λ₀
            [0.660959, 0.660959, 1.0, 0.5, 0.5, 1.0],    # Q₀ → Z
            [0.0, 0.5, 0.5, 0.195580, 0.695580, 0.5],    # T → G₀
            [0.804420, 0.304420, 0.5, 0.5, 0.0, 0.5],    # H₀ → Y
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],              # Γ → L
            [0.0, 0.0, 0.0, 0.0, -0.5, -0.5],            # Γ → T'
            [0.0, -0.5, -0.5, -0.5, -0.5, -1.0],         # T' → Z'
            [-0.5, -0.5, -1.0, -0.5, 0.0, -0.5],         # Z' → Y'
            [-0.5, 0.0, -0.5, 0.0, 0.0, 0.0],            # Y' → Γ
            [0.0, 0.0, 0.0, -0.339041, -0.339041, 0.0],  # Γ → Λ₀'
            [-0.660959, -0.660959, -1.0, -0.5, -0.5, -1.0], # Q₀' → Z'
            [0.0, -0.5, -0.5, -0.195580, -0.695580, -0.5], # T' → G₀'
            [-0.804420, -0.304420, -0.5, -0.5, 0.0, -0.5], # H₀' → Y'
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5]            # Γ → L'
        ],
        "labels": ["GAMMA", "T", "Z", "Y", "GAMMA", "LAMBDA_0", "|", "Q_0", "Z", "|", "T", "G_0", "|", "H_0", "Y", "|", "GAMMA", "L", "|", "GAMMA", "T'", "Z'", "Y'", "GAMMA", "LAMBDA_0'", "|", "Q_0'", "Z'", "|", "T'", "G_0'", "|", "H_0'", "Y'", "|", "GAMMA", "L'"]
    },
    
    # Non-inversion versions for Bravais lattices
    "aP2_noinv": {
        # Triclinic P1 without inversion (aP2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],      # Y → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → Z
            [0.5, 0.5, 0.5, 0.0, 0.0, 0.0],      # R → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],      # Γ → T
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],      # U → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],      # Γ → V
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.0],     # Γ → X'
            [0.0, -0.5, 0.0, 0.0, 0.0, 0.0],     # Y' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],     # Γ → Z'
            [-0.5, -0.5, -0.5, 0.0, 0.0, 0.0],   # R' → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, -0.5],    # Γ → T'
            [-0.5, 0.0, -0.5, 0.0, 0.0, 0.0],    # U' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.0]     # Γ → V'
        ],
        "labels": ["GAMMA", "X", "|", "Y", "GAMMA", "|", "GAMMA", "Z", "|", "R", "GAMMA", "|", "GAMMA", "T", "|", "U", "GAMMA", "|", "GAMMA", "V", "|", "GAMMA", "X'", "|", "Y'", "GAMMA", "|", "GAMMA", "Z'", "|", "R'", "GAMMA", "|", "GAMMA", "T'", "|", "U'", "GAMMA", "|", "GAMMA", "V'"]
    },
    "aP3_noinv": {
        # Triclinic P1 without inversion (aP3)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],      # Y → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → Z
            [-0.5, -0.5, 0.5, 0.0, 0.0, 0.0],    # R₂ → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.5],     # Γ → T₂
            [-0.5, 0.0, 0.5, 0.0, 0.0, 0.0],     # U₂ → Γ
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.0],     # Γ → V₂
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.0],     # Γ → X'
            [0.0, -0.5, 0.0, 0.0, 0.0, 0.0],     # Y' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],     # Γ → Z'
            [0.5, 0.5, -0.5, 0.0, 0.0, 0.0],     # R₂' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, -0.5],     # Γ → T₂'
            [0.5, 0.0, -0.5, 0.0, 0.0, 0.0],     # U₂' → Γ
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.0]      # Γ → V₂'
        ],
        "labels": ["GAMMA", "X", "|", "Y", "GAMMA", "|", "GAMMA", "Z", "|", "R_2", "GAMMA", "|", "GAMMA", "T_2", "|", "U_2", "GAMMA", "|", "GAMMA", "V_2", "|", "GAMMA", "X'", "|", "Y'", "GAMMA", "|", "GAMMA", "Z'", "|", "R_2'", "GAMMA", "|", "GAMMA", "T_2'", "|", "U_2'", "GAMMA", "|", "GAMMA", "V_2'"]
    },
    "cF1_noinv": {
        # Cubic face-centered without inversion (F23)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],      # Γ → X
            [0.5, 0.0, 0.5, 0.625, 0.25, 0.625], # X → U
            [0.375, 0.375, 0.75, 0.0, 0.0, 0.0], # K → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → L
            [0.5, 0.5, 0.5, 0.5, 0.25, 0.75],    # L → W
            [0.5, 0.25, 0.75, 0.5, 0.0, 0.5],    # W → X
            [0.5, 0.0, 0.5, 0.75, 0.25, 0.5],    # X → W₂
            [0.0, 0.0, 0.0, -0.5, 0.0, -0.5],    # Γ → X'
            [-0.5, 0.0, -0.5, -0.625, -0.25, -0.625], # X' → U'
            [-0.375, -0.375, -0.75, 0.0, 0.0, 0.0], # K' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5],   # Γ → L'
            [-0.5, -0.5, -0.5, -0.5, -0.25, -0.75], # L' → W'
            [-0.5, -0.25, -0.75, -0.5, 0.0, -0.5], # W' → X'
            [-0.5, 0.0, -0.5, -0.75, -0.25, -0.5] # X' → W₂'
        ],
        "labels": ["GAMMA", "X", "U", "|", "K", "GAMMA", "L", "W", "X", "W_2", "|", "GAMMA", "X'", "U'", "|", "K'", "GAMMA", "L'", "W'", "X'", "W_2'"]
    },
    "cF2_noinv": {
        # Cubic face-centered without inversion (F-43m)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],      # Γ → X
            [0.5, 0.0, 0.5, 0.625, 0.25, 0.625], # X → U
            [0.375, 0.375, 0.75, 0.0, 0.0, 0.0], # K → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → L
            [0.5, 0.5, 0.5, 0.5, 0.25, 0.75],    # L → W
            [0.5, 0.25, 0.75, 0.5, 0.0, 0.5],    # W → X
            [0.0, 0.0, 0.0, -0.5, 0.0, -0.5],    # Γ → X'
            [-0.5, 0.0, -0.5, -0.625, -0.25, -0.625], # X' → U'
            [-0.375, -0.375, -0.75, 0.0, 0.0, 0.0], # K' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5],   # Γ → L'
            [-0.5, -0.5, -0.5, -0.5, -0.25, -0.75], # L' → W'
            [-0.5, -0.25, -0.75, -0.5, 0.0, -0.5] # W' → X'
        ],
        "labels": ["GAMMA", "X", "U", "|", "K", "GAMMA", "L", "W", "X", "|", "GAMMA", "X'", "U'", "|", "K'", "GAMMA", "L'", "W'", "X'"]
    },
    "cI1_noinv": {
        # Cubic body-centered without inversion (I-43m)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.5],     # Γ → H
            [0.5, -0.5, 0.5, 0.0, 0.0, 0.5],     # H → N
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],      # N → Γ
            [0.0, 0.0, 0.0, 0.25, 0.25, 0.25],   # Γ → P
            [0.25, 0.25, 0.25, 0.5, -0.5, 0.5],  # P → H
            [0.25, 0.25, 0.25, 0.0, 0.0, 0.5],   # P → N
            [0.0, 0.0, 0.0, -0.5, 0.5, -0.5],    # Γ → H'
            [-0.5, 0.5, -0.5, 0.0, 0.0, -0.5],   # H' → N'
            [0.0, 0.0, -0.5, 0.0, 0.0, 0.0],     # N' → Γ
            [0.0, 0.0, 0.0, -0.25, -0.25, -0.25], # Γ → P'
            [-0.25, -0.25, -0.25, -0.5, 0.5, -0.5], # P' → H'
            [-0.25, -0.25, -0.25, 0.0, 0.0, -0.5] # P' → N'
        ],
        "labels": ["GAMMA", "H", "N", "GAMMA", "P", "H", "|", "P", "N", "|", "GAMMA", "H'", "N'", "GAMMA", "P'", "H'", "|", "P'", "N'"]
    },
    "cP1_noinv": {
        # Cubic primitive without inversion (P2_13)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.5, 0.5, 0.0],      # X → M
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],      # M → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → R
            [0.5, 0.5, 0.5, 0.0, 0.5, 0.0],      # R → X
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0],      # R → M
            [0.5, 0.5, 0.0, 0.5, 0.0, 0.0],      # M → X₁
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],     # Γ → X'
            [0.0, -0.5, 0.0, -0.5, -0.5, 0.0],   # X' → M'
            [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0],    # M' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5],   # Γ → R'
            [-0.5, -0.5, -0.5, 0.0, -0.5, 0.0],  # R' → X'
            [-0.5, -0.5, -0.5, -0.5, -0.5, 0.0], # R' → M'
            [-0.5, -0.5, 0.0, -0.5, 0.0, 0.0]    # M' → X₁'
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "R", "X", "|", "R", "M", "|", "M", "X_1", "|", "GAMMA", "X'", "M'", "GAMMA", "R'", "X'", "|", "R'", "M'", "|", "M'", "X_1'"]
    },
    "cP2_noinv": {
        # Cubic primitive without inversion (P-43m)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.5, 0.5, 0.0],      # X → M
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],      # M → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],      # Γ → R
            [0.5, 0.5, 0.5, 0.0, 0.5, 0.0],      # R → X
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0],      # R → M
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],     # Γ → X'
            [0.0, -0.5, 0.0, -0.5, -0.5, 0.0],   # X' → M'
            [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0],    # M' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5],   # Γ → R'
            [-0.5, -0.5, -0.5, 0.0, -0.5, 0.0],  # R' → X'
            [-0.5, -0.5, -0.5, -0.5, -0.5, 0.0]  # R' → M'
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "R", "X", "|", "R", "M", "|", "GAMMA", "X'", "M'", "GAMMA", "R'", "X'", "|", "R'", "M'"]
    },
    "hP1_noinv": {
        # Hexagonal primitive without inversion (P3)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → M
            [0.5, 0.0, 0.0, 1/3, 1/3, 0.0],      # M → K
            [1/3, 1/3, 0.0, 0.0, 0.0, 0.0],      # K → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → A
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.5],      # A → L
            [0.5, 0.0, 0.5, 1/3, 1/3, 0.5],      # L → H
            [1/3, 1/3, 0.5, 0.0, 0.0, 0.5],      # H → A
            [0.5, 0.0, 0.5, 0.5, 0.0, 0.0],      # L → M
            [1/3, 1/3, 0.5, 1/3, 1/3, 0.0],      # H → K
            [1/3, 1/3, 0.0, 1/3, 1/3, -0.5],     # K → H₂
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.0],     # Γ → M'
            [-0.5, 0.0, 0.0, -1/3, -1/3, 0.0],   # M' → K'
            [-1/3, -1/3, 0.0, 0.0, 0.0, 0.0],    # K' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],     # Γ → A'
            [0.0, 0.0, -0.5, -0.5, 0.0, -0.5],   # A' → L'
            [-0.5, 0.0, -0.5, -1/3, -1/3, -0.5], # L' → H'
            [-1/3, -1/3, -0.5, 0.0, 0.0, -0.5],  # H' → A'
            [-0.5, 0.0, -0.5, -0.5, 0.0, 0.0],   # L' → M'
            [-1/3, -1/3, -0.5, -1/3, -1/3, 0.0], # H' → K'
            [-1/3, -1/3, 0.0, -1/3, -1/3, 0.5]   # K' → H₂'
        ],
        "labels": ["GAMMA", "M", "K", "GAMMA", "A", "L", "H", "A", "|", "L", "M", "|", "H", "K", "|", "K", "H_2", "|", "GAMMA", "M'", "K'", "GAMMA", "A'", "L'", "H'", "A'", "|", "L'", "M'", "|", "H'", "K'", "|", "K'", "H_2'"]
    },
    "hP2_noinv": {
        # Hexagonal primitive without inversion (P-6m2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → M
            [0.5, 0.0, 0.0, 1/3, 1/3, 0.0],      # M → K
            [1/3, 1/3, 0.0, 0.0, 0.0, 0.0],      # K → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → A
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.5],      # A → L
            [0.5, 0.0, 0.5, 1/3, 1/3, 0.5],      # L → H
            [1/3, 1/3, 0.5, 0.0, 0.0, 0.5],      # H → A
            [0.5, 0.0, 0.5, 0.5, 0.0, 0.0],      # L → M
            [1/3, 1/3, 0.5, 1/3, 1/3, 0.0],      # H → K
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.0],     # Γ → M'
            [-0.5, 0.0, 0.0, -1/3, -1/3, 0.0],   # M' → K'
            [-1/3, -1/3, 0.0, 0.0, 0.0, 0.0],    # K' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],     # Γ → A'
            [0.0, 0.0, -0.5, -0.5, 0.0, -0.5],   # A' → L'
            [-0.5, 0.0, -0.5, -1/3, -1/3, -0.5], # L' → H'
            [-1/3, -1/3, -0.5, 0.0, 0.0, -0.5],  # H' → A'
            [-0.5, 0.0, -0.5, -0.5, 0.0, 0.0],   # L' → M'
            [-1/3, -1/3, -0.5, -1/3, -1/3, 0.0]  # H' → K'
        ],
        "labels": ["GAMMA", "M", "K", "GAMMA", "A", "L", "H", "A", "|", "L", "M", "|", "H", "K", "|", "GAMMA", "M'", "K'", "GAMMA", "A'", "L'", "H'", "A'", "|", "L'", "M'", "|", "H'", "K'"]
    },
    "hR1_noinv": {
        # Rhombohedral without inversion (R3m)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],              # Γ → T
            [0.5, 0.5, 0.5, 0.744565, 0.255435, 0.5],    # T → H₂
            [0.5, -0.255435, 0.255435, 0.5, 0.0, 0.0],   # H₀ → L
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],              # L → Γ
            [0.0, 0.0, 0.0, 0.377717, -0.377717, 0.0],   # Γ → S₀
            [0.622283, 0.0, 0.377717, 0.5, 0.0, 0.5],    # S₂ → F
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],              # F → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5],           # Γ → T'
            [-0.5, -0.5, -0.5, -0.744565, -0.255435, -0.5], # T' → H₂'
            [-0.5, 0.255435, -0.255435, -0.5, 0.0, 0.0], # H₀' → L'
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],             # L' → Γ
            [0.0, 0.0, 0.0, -0.377717, 0.377717, 0.0],   # Γ → S₀'
            [-0.622283, 0.0, -0.377717, -0.5, 0.0, -0.5], # S₂' → F'
            [-0.5, 0.0, -0.5, 0.0, 0.0, 0.0]             # F' → Γ
        ],
        "labels": ["GAMMA", "T", "H_2", "|", "H_0", "L", "GAMMA", "S_0", "|", "S_2", "F", "GAMMA", "T'", "H_2'", "|", "H_0'", "L'", "GAMMA", "S_0'", "|", "S_2'", "F'", "GAMMA"]
    },
    "hR2_noinv": {
        # Rhombohedral without inversion (R3m variant 2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],              # Γ → L
            [0.5, 0.0, 0.0, 0.5, -0.5, 0.5],             # L → T
            [0.5, -0.5, 0.5, 0.302174, -0.697826, 0.302174], # T → P₀
            [0.302174, 0.302174, 0.302174, 0.0, 0.0, 0.0], # P₂ → Γ
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.0],             # Γ → F
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.0],             # Γ → L'
            [-0.5, 0.0, 0.0, -0.5, 0.5, -0.5],           # L' → T'
            [-0.5, 0.5, -0.5, -0.302174, 0.697826, -0.302174], # T' → P₀'
            [-0.302174, -0.302174, -0.302174, 0.0, 0.0, 0.0], # P₂' → Γ
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.0]              # Γ → F'
        ],
        "labels": ["GAMMA", "L", "T", "P_0", "|", "P_2", "GAMMA", "F", "|", "GAMMA", "L'", "T'", "P_0'", "|", "P_2'", "GAMMA", "F'"]
    },
    "mC1_noinv": {
        # Monoclinic C-centered without inversion (Cc)
        "segments": [
            [0.0, 0.0, 0.0, 0.386966, 0.386966, 0.0],    # Γ → C
            [-0.386966, 0.613034, 0.0, -0.5, 0.5, 0.0],  # C₂ → Y₂
            [-0.5, 0.5, 0.0, 0.0, 0.0, 0.0],             # Y₂ → Γ
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.5],             # Γ → M₂
            [-0.5, 0.5, 0.5, -0.366050, 0.633950, 0.5],  # M₂ → D
            [0.366050, 0.366050, 0.5, 0.0, 0.0, 0.5],    # D₂ → A
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],              # A → Γ
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],              # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → V₂
            [0.0, 0.0, 0.0, -0.386966, -0.386966, 0.0],  # Γ → C'
            [0.386966, -0.613034, 0.0, 0.5, -0.5, 0.0],  # C₂' → Y₂'
            [0.5, -0.5, 0.0, 0.0, 0.0, 0.0],             # Y₂' → Γ
            [0.0, 0.0, 0.0, 0.5, -0.5, -0.5],            # Γ → M₂'
            [0.5, -0.5, -0.5, 0.366050, -0.633950, -0.5], # M₂' → D'
            [-0.366050, -0.366050, -0.5, 0.0, 0.0, -0.5], # D₂' → A'
            [0.0, 0.0, -0.5, 0.0, 0.0, 0.0],             # A' → Γ
            [0.0, -0.5, -0.5, 0.0, 0.0, 0.0],            # L₂' → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0]              # Γ → V₂'
        ],
        "labels": ["GAMMA", "C", "C_2", "Y_2", "GAMMA", "M_2", "D", "D_2", "A", "GAMMA", "|", "L_2", "GAMMA", "|", "GAMMA", "V_2", "|", "GAMMA", "C'", "C_2'", "Y_2'", "GAMMA", "M_2'", "D'", "D_2'", "A'", "GAMMA", "|", "L_2'", "GAMMA", "|", "GAMMA", "V_2'"]
    },
    "mC2_noinv": {
        # Monoclinic C-centered without inversion (C2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],      # Γ → Y
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.5],      # Y → M
            [0.5, 0.5, 0.5, 0.0, 0.0, 0.5],      # M → A
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],      # A → Γ
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],      # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → V₂
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.0],    # Γ → Y'
            [-0.5, -0.5, 0.0, -0.5, -0.5, -0.5], # Y' → M'
            [-0.5, -0.5, -0.5, 0.0, 0.0, -0.5],  # M' → A'
            [0.0, 0.0, -0.5, 0.0, 0.0, 0.0],     # A' → Γ
            [0.0, -0.5, -0.5, 0.0, 0.0, 0.0],    # L₂' → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0]      # Γ → V₂'
        ],
        "labels": ["GAMMA", "Y", "M", "A", "GAMMA", "|", "L_2", "GAMMA", "|", "GAMMA", "V_2", "|", "GAMMA", "Y'", "M'", "A'", "GAMMA", "|", "L_2'", "GAMMA", "|", "GAMMA", "V_2'"]
    },
    "mC3_noinv": {
        # Monoclinic C-centered without inversion (Cm)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → A
            [0.0, 0.0, 0.5, 0.389211, 0.389211, 0.5],    # A → I₂
            [-0.389211, 0.610789, 0.5, -0.5, 0.5, 0.5],  # I → M₂
            [-0.5, 0.5, 0.5, 0.0, 0.0, 0.0],             # M₂ → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],              # Γ → Y
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],              # L₂ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → V₂
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → A'
            [0.0, 0.0, -0.5, -0.389211, -0.389211, -0.5], # A' → I₂'
            [0.389211, -0.610789, -0.5, 0.5, -0.5, -0.5], # I' → M₂'
            [0.5, -0.5, -0.5, 0.0, 0.0, 0.0],            # M₂' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.0],            # Γ → Y'
            [0.0, -0.5, -0.5, 0.0, 0.0, 0.0],            # L₂' → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0]              # Γ → V₂'
        ],
        "labels": ["GAMMA", "A", "I_2", "I", "M_2", "GAMMA", "Y", "|", "L_2", "GAMMA", "|", "GAMMA", "V_2", "|", "GAMMA", "A'", "I_2'", "I'", "M_2'", "GAMMA", "Y'", "|", "L_2'", "GAMMA", "|", "GAMMA", "V_2'"]
    },
    "mP1_noinv": {
        # Monoclinic primitive without inversion (Pc)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → Z
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],      # Z → D
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],      # D → B
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],      # B → Γ
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.5],     # Γ → A
            [-0.5, 0.0, 0.5, -0.5, 0.5, 0.5],    # A → E
            [-0.5, 0.5, 0.5, 0.0, 0.5, 0.0],     # E → Z
            [0.0, 0.5, 0.0, -0.5, 0.5, 0.0],     # Z → C₂
            [-0.5, 0.5, 0.0, -0.5, 0.0, 0.0],    # C₂ → Y₂
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],     # Y₂ → Γ
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],     # Γ → Z'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],   # Z' → D'
            [0.0, -0.5, -0.5, 0.0, 0.0, -0.5],   # D' → B'
            [0.0, 0.0, -0.5, 0.0, 0.0, 0.0],     # B' → Γ
            [0.0, 0.0, 0.0, 0.5, 0.0, -0.5],     # Γ → A'
            [0.5, 0.0, -0.5, 0.5, -0.5, -0.5],   # A' → E'
            [0.5, -0.5, -0.5, 0.0, -0.5, 0.0],   # E' → Z'
            [0.0, -0.5, 0.0, 0.5, -0.5, 0.0],    # Z' → C₂'
            [0.5, -0.5, 0.0, 0.5, 0.0, 0.0],     # C₂' → Y₂'
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]       # Y₂' → Γ
        ],
        "labels": ["GAMMA", "Z", "D", "B", "GAMMA", "A", "E", "Z", "C_2", "Y_2", "GAMMA", "|", "GAMMA", "Z'", "D'", "B'", "GAMMA", "A'", "E'", "Z'", "C_2'", "Y_2'", "GAMMA"]
    },
    "oA1_noinv": {
        # Orthorhombic A-centered without inversion (Amm2)
        "segments": [
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.0],             # Γ → Y
            [-0.5, 0.5, 0.0, -0.276078, 0.723922, 0.0],  # Y → C₀
            [0.276078, 0.276078, 0.0, 0.0, 0.0, 0.0],    # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, 0.276078, 0.276078, 0.5],    # Z → A₀
            [-0.276078, 0.723922, 0.5, -0.5, 0.5, 0.5],  # E₀ → T
            [-0.5, 0.5, 0.5, -0.5, 0.5, 0.0],            # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, -0.5, 0.5, 0.5],             # Z → T
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.0],             # Γ → Y'
            [0.5, -0.5, 0.0, 0.276078, -0.723922, 0.0],  # Y' → C₀'
            [-0.276078, -0.276078, 0.0, 0.0, 0.0, 0.0],  # Σ₀' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → Z'
            [0.0, 0.0, -0.5, -0.276078, -0.276078, -0.5], # Z' → A₀'
            [0.276078, -0.723922, -0.5, 0.5, -0.5, -0.5], # E₀' → T'
            [0.5, -0.5, -0.5, 0.5, -0.5, 0.0],           # T' → Y'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → S'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],           # S' → R'
            [0.0, -0.5, -0.5, 0.0, 0.0, -0.5],           # R' → Z'
            [0.0, 0.0, -0.5, 0.5, -0.5, -0.5]            # Z' → T'
        ],
        "labels": ["GAMMA", "Y", "C_0", "|", "SIGMA_0", "GAMMA", "Z", "A_0", "|", "E_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T", "|", "GAMMA", "Y'", "C_0'", "|", "SIGMA_0'", "GAMMA", "Z'", "A_0'", "|", "E_0'", "T'", "Y'", "|", "GAMMA", "S'", "R'", "Z'", "T'"]
    },
    "oA2_noinv": {
        # Orthorhombic A-centered without inversion (Amm2 variant 2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],              # Γ → Y
            [0.5, 0.5, 0.0, 0.335185, 0.664815, 0.0],    # Y → F₀
            [-0.335185, 0.335185, 0.0, 0.0, 0.0, 0.0],   # Δ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, -0.335185, 0.335185, 0.5],   # Z → B₀
            [0.335185, 0.664815, 0.5, 0.5, 0.5, 0.5],    # G₀ → T
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0],              # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, 0.5, 0.5, 0.5],              # Z → T
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.0],            # Γ → Y'
            [-0.5, -0.5, 0.0, -0.335185, -0.664815, 0.0], # Y' → F₀'
            [0.335185, -0.335185, 0.0, 0.0, 0.0, 0.0],   # Δ₀' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → Z'
            [0.0, 0.0, -0.5, 0.335185, -0.335185, -0.5], # Z' → B₀'
            [-0.335185, -0.664815, -0.5, -0.5, -0.5, -0.5], # G₀' → T'
            [-0.5, -0.5, -0.5, -0.5, -0.5, 0.0],         # T' → Y'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → S'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],           # S' → R'
            [0.0, -0.5, -0.5, 0.0, 0.0, -0.5],           # R' → Z'
            [0.0, 0.0, -0.5, -0.5, -0.5, -0.5]           # Z' → T'
        ],
        "labels": ["GAMMA", "Y", "F_0", "|", "DELTA_0", "GAMMA", "Z", "B_0", "|", "G_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T", "|", "GAMMA", "Y'", "F_0'", "|", "DELTA_0'", "GAMMA", "Z'", "B_0'", "|", "G_0'", "T'", "Y'", "|", "GAMMA", "S'", "R'", "Z'", "T'"]
    },
    "oC1_noinv": {
        # Orthorhombic C-centered without inversion (Cmc2_1)
        "segments": [
            [0.0, 0.0, 0.0, -0.5, 0.5, 0.0],             # Γ → Y
            [-0.5, 0.5, 0.0, -0.281380, 0.718620, 0.0],  # Y → C₀
            [0.281380, 0.281380, 0.0, 0.0, 0.0, 0.0],    # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, 0.281380, 0.281380, 0.5],    # Z → A₀
            [-0.281380, 0.718620, 0.5, -0.5, 0.5, 0.5],  # E₀ → T
            [-0.5, 0.5, 0.5, -0.5, 0.5, 0.0],            # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, -0.5, 0.5, 0.5],             # Z → T
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.0],             # Γ → Y'
            [0.5, -0.5, 0.0, 0.281380, -0.718620, 0.0],  # Y' → C₀'
            [-0.281380, -0.281380, 0.0, 0.0, 0.0, 0.0],  # Σ₀' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → Z'
            [0.0, 0.0, -0.5, -0.281380, -0.281380, -0.5], # Z' → A₀'
            [0.281380, -0.718620, -0.5, 0.5, -0.5, -0.5], # E₀' → T'
            [0.5, -0.5, -0.5, 0.5, -0.5, 0.0],           # T' → Y'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → S'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],           # S' → R'
            [0.0, -0.5, -0.5, 0.0, 0.0, -0.5],           # R' → Z'
            [0.0, 0.0, -0.5, 0.5, -0.5, -0.5]            # Z' → T'
        ],
        "labels": ["GAMMA", "Y", "C_0", "SIGMA_0", "GAMMA", "Z", "A_0", "E_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T", "|", "GAMMA", "Y'", "C_0'", "SIGMA_0'", "GAMMA", "Z'", "A_0'", "E_0'", "T'", "Y'", "|", "GAMMA", "S'", "R'", "Z'", "T'"]
    },
    "oC2_noinv": {
        # Orthorhombic C-centered without inversion (Cmc2_1 variant 2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],              # Γ → Y
            [0.5, 0.5, 0.0, 0.346380, 0.653620, 0.0],    # Y → F₀
            [-0.346380, 0.346380, 0.0, 0.0, 0.0, 0.0],   # Δ₀ → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → Z
            [0.0, 0.0, 0.5, -0.346380, 0.346380, 0.5],   # Z → B₀
            [0.346380, 0.653620, 0.5, 0.5, 0.5, 0.5],    # G₀ → T
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0],              # T → Y
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → S
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],              # S → R
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],              # R → Z
            [0.0, 0.0, 0.5, 0.5, 0.5, 0.5],              # Z → T
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.0],            # Γ → Y'
            [-0.5, -0.5, 0.0, -0.346380, -0.653620, 0.0], # Y' → F₀'
            [0.346380, -0.346380, 0.0, 0.0, 0.0, 0.0],   # Δ₀' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → Z'
            [0.0, 0.0, -0.5, 0.346380, -0.346380, -0.5], # Z' → B₀'
            [-0.346380, -0.653620, -0.5, -0.5, -0.5, -0.5], # G₀' → T'
            [-0.5, -0.5, -0.5, -0.5, -0.5, 0.0],         # T' → Y'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → S'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],           # S' → R'
            [0.0, -0.5, -0.5, 0.0, 0.0, -0.5],           # R' → Z'
            [0.0, 0.0, -0.5, -0.5, -0.5, -0.5]           # Z' → T'
        ],
        "labels": ["GAMMA", "Y", "F_0", "|", "DELTA_0", "GAMMA", "Z", "B_0", "|", "G_0", "T", "Y", "|", "GAMMA", "S", "R", "Z", "T", "|", "GAMMA", "Y'", "F_0'", "|", "DELTA_0'", "GAMMA", "Z'", "B_0'", "|", "G_0'", "T'", "Y'", "|", "GAMMA", "S'", "R'", "Z'", "T'"]
    },
    "oF1_noinv": {
        # Orthorhombic face-centered without inversion (Fmm2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],              # Γ → Y
            [0.5, 0.0, 0.5, 1.0, 0.5, 0.5],              # Y → T
            [1.0, 0.5, 0.5, 0.5, 0.5, 0.0],              # T → Z
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],              # Z → Γ
            [0.0, 0.0, 0.0, 0.0, 0.3, 0.3],              # Γ → Σ₀
            [1.0, 0.7, 0.7, 1.0, 0.5, 0.5],              # U₀ → T
            [0.5, 0.0, 0.5, 0.5, 0.228633, 0.728633],    # Y → C₀
            [0.5, 0.771367, 0.271367, 0.5, 0.5, 0.0],    # A₀ → Z
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],              # Γ → L
            [0.0, 0.0, 0.0, -0.5, 0.0, -0.5],            # Γ → Y'
            [-0.5, 0.0, -0.5, -1.0, -0.5, -0.5],         # Y' → T'
            [-1.0, -0.5, -0.5, -0.5, -0.5, 0.0],         # T' → Z'
            [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0],            # Z' → Γ
            [0.0, 0.0, 0.0, 0.0, -0.3, -0.3],            # Γ → Σ₀'
            [-1.0, -0.7, -0.7, -1.0, -0.5, -0.5],        # U₀' → T'
            [-0.5, 0.0, -0.5, -0.5, -0.228633, -0.728633], # Y' → C₀'
            [-0.5, -0.771367, -0.271367, -0.5, -0.5, 0.0], # A₀' → Z'
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5]           # Γ → L'
        ],
        "labels": ["GAMMA", "Y", "T", "Z", "GAMMA", "SIGMA_0", "|", "U_0", "T", "|", "Y", "C_0", "|", "A_0", "Z", "|", "GAMMA", "L", "|", "GAMMA", "Y'", "T'", "Z'", "GAMMA", "SIGMA_0'", "|", "U_0'", "T'", "|", "Y'", "C_0'", "|", "A_0'", "Z'", "|", "GAMMA", "L'"]
    },
    "oF3_noinv": {
        # Orthorhombic face-centered without inversion (Fmm2 variant 3)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.5],              # Γ → Y
            [0.5, 0.0, 0.5, 0.5, 0.241963, 0.741963],    # Y → C₀
            [0.5, 0.758037, 0.258037, 0.5, 0.5, 0.0],    # A₀ → Z
            [0.5, 0.5, 0.0, 0.782831, 0.5, 0.282831],    # Z → B₀
            [0.217169, 0.5, 0.717169, 0.0, 0.5, 0.5],    # D₀ → T
            [0.0, 0.5, 0.5, 0.224916, 0.724916, 0.5],    # T → G₀
            [0.775084, 0.275084, 0.5, 0.5, 0.0, 0.5],    # H₀ → Y
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],              # T → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0],              # Γ → Z
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.5],              # Γ → L
            [0.0, 0.0, 0.0, -0.5, 0.0, -0.5],            # Γ → Y'
            [-0.5, 0.0, -0.5, -0.5, -0.241963, -0.741963], # Y' → C₀'
            [-0.5, -0.758037, -0.258037, -0.5, -0.5, 0.0], # A₀' → Z'
            [-0.5, -0.5, 0.0, -0.782831, -0.5, -0.282831], # Z' → B₀'
            [-0.217169, -0.5, -0.717169, 0.0, -0.5, -0.5], # D₀' → T'
            [0.0, -0.5, -0.5, -0.224916, -0.724916, -0.5], # T' → G₀'
            [-0.775084, -0.275084, -0.5, -0.5, 0.0, -0.5], # H₀' → Y'
            [0.0, -0.5, -0.5, 0.0, 0.0, 0.0],            # T' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.0],            # Γ → Z'
            [0.0, 0.0, 0.0, -0.5, -0.5, -0.5]           # Γ → L'
        ],
        "labels": ["GAMMA", "Y", "C_0", "|", "A_0", "Z", "B_0", "|", "D_0", "T", "G_0", "|", "H_0", "Y", "|", "T", "GAMMA", "Z", "|", "GAMMA", "L", "|", "GAMMA", "Y'", "C_0'", "|", "A_0'", "Z'", "B_0'", "|", "D_0'", "T'", "G_0'", "|", "H_0'", "Y'", "|", "T'", "GAMMA", "Z'", "|", "GAMMA", "L'"]
    },
    "oI1_noinv": {
        # Orthorhombic body-centered without inversion (Imm2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.5, -0.5],             # Γ → X
            [0.5, 0.5, -0.5, 0.268084, 0.731916, -0.268084], # X → F₂
            [-0.268084, 0.268084, 0.268084, 0.0, 0.0, 0.0], # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.277064, -0.277064, 0.277064], # Γ → Y₀
            [0.722936, 0.277064, -0.277064, 0.5, 0.5, -0.5], # U₀ → X
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → R
            [0.0, 0.5, 0.0, 0.25, 0.25, 0.25],           # R → W
            [0.25, 0.25, 0.25, 0.5, 0.0, 0.0],           # W → S
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],              # S → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → T
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25],           # T → W
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.5],            # Γ → X'
            [-0.5, -0.5, 0.5, -0.268084, -0.731916, 0.268084], # X' → F₂'
            [0.268084, -0.268084, -0.268084, 0.0, 0.0, 0.0], # Σ₀' → Γ
            [0.0, 0.0, 0.0, -0.277064, 0.277064, -0.277064], # Γ → Y₀'
            [-0.722936, -0.277064, 0.277064, -0.5, -0.5, 0.5], # U₀' → X'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → R'
            [0.0, -0.5, 0.0, -0.25, -0.25, -0.25],       # R' → W'
            [-0.25, -0.25, -0.25, -0.5, 0.0, 0.0],       # W' → S'
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],             # S' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → T'
            [0.0, 0.0, -0.5, -0.25, -0.25, -0.25]        # T' → W'
        ],
        "labels": ["GAMMA", "X", "F_2", "|", "SIGMA_0", "GAMMA", "Y_0", "|", "U_0", "X", "|", "GAMMA", "R", "W", "S", "GAMMA", "T", "W", "|", "GAMMA", "X'", "F_2'", "|", "SIGMA_0'", "GAMMA", "Y_0'", "|", "U_0'", "X'", "|", "GAMMA", "R'", "W'", "S'", "GAMMA", "T'", "W'"]
    },
    "oI3_noinv": {
        # Orthorhombic body-centered without inversion (Imm2 variant 3)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, -0.5, 0.5],             # Γ → X
            [0.5, -0.5, 0.5, 0.340078, -0.340078, 0.659922], # X → F₀
            [-0.340078, 0.340078, 0.340078, 0.0, 0.0, 0.0], # Σ₀ → Γ
            [0.0, 0.0, 0.0, 0.351681, 0.351681, -0.351681], # Γ → Λ₀
            [-0.351681, 0.648319, 0.351681, 0.5, -0.5, 0.5], # G₀ → X
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],              # Γ → R
            [0.0, 0.5, 0.0, 0.25, 0.25, 0.25],           # R → W
            [0.25, 0.25, 0.25, 0.5, 0.0, 0.0],           # W → S
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],              # S → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → T
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25],           # T → W
            [0.0, 0.0, 0.0, -0.5, 0.5, -0.5],            # Γ → X'
            [-0.5, 0.5, -0.5, -0.340078, 0.340078, -0.659922], # X' → F₀'
            [0.340078, -0.340078, -0.340078, 0.0, 0.0, 0.0], # Σ₀' → Γ
            [0.0, 0.0, 0.0, -0.351681, -0.351681, 0.351681], # Γ → Λ₀'
            [0.351681, -0.648319, -0.351681, -0.5, 0.5, -0.5], # G₀' → X'
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],             # Γ → R'
            [0.0, -0.5, 0.0, -0.25, -0.25, -0.25],       # R' → W'
            [-0.25, -0.25, -0.25, -0.5, 0.0, 0.0],       # W' → S'
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],             # S' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → T'
            [0.0, 0.0, -0.5, -0.25, -0.25, -0.25]        # T' → W'
        ],
        "labels": ["GAMMA", "X", "F_0", "SIGMA_0", "GAMMA", "LAMBDA_0", "G_0", "X", "|", "GAMMA", "R", "W", "S", "GAMMA", "T", "W", "|", "GAMMA", "X'", "F_0'", "SIGMA_0'", "GAMMA", "LAMBDA_0'", "G_0'", "X'", "|", "GAMMA", "R'", "W'", "S'", "GAMMA", "T'", "W'"]
    },
    "oP1_noinv": {
        # Orthorhombic primitive without inversion (Pmm2)
        "segments": [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],      # Γ → X
            [0.5, 0.0, 0.0, 0.5, 0.5, 0.0],      # X → S
            [0.5, 0.5, 0.0, 0.0, 0.5, 0.0],      # S → Y
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],      # Y → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → Z
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.5],      # Z → U
            [0.5, 0.0, 0.5, 0.5, 0.5, 0.5],      # U → R
            [0.5, 0.5, 0.5, 0.0, 0.5, 0.5],      # R → T
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5],      # T → Z
            [0.5, 0.0, 0.0, 0.5, 0.0, 0.5],      # X → U
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],      # Y → T
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.5],      # S → R
            [0.0, 0.0, 0.0, -0.5, 0.0, 0.0],     # Γ → X'
            [-0.5, 0.0, 0.0, -0.5, -0.5, 0.0],   # X' → S'
            [-0.5, -0.5, 0.0, 0.0, -0.5, 0.0],   # S' → Y'
            [0.0, -0.5, 0.0, 0.0, 0.0, 0.0],     # Y' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],     # Γ → Z'
            [0.0, 0.0, -0.5, -0.5, 0.0, -0.5],   # Z' → U'
            [-0.5, 0.0, -0.5, -0.5, -0.5, -0.5], # U' → R'
            [-0.5, -0.5, -0.5, 0.0, -0.5, -0.5], # R' → T'
            [0.0, -0.5, -0.5, 0.0, 0.0, -0.5],   # T' → Z'
            [-0.5, 0.0, 0.0, -0.5, 0.0, -0.5],   # X' → U'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],   # Y' → T'
            [-0.5, -0.5, 0.0, -0.5, -0.5, -0.5]  # S' → R'
        ],
        "labels": ["GAMMA", "X", "S", "Y", "GAMMA", "Z", "U", "R", "T", "Z", "|", "X", "U", "|", "Y", "T", "|", "S", "R", "|", "GAMMA", "X'", "S'", "Y'", "GAMMA", "Z'", "U'", "R'", "T'", "Z'", "|", "X'", "U'", "|", "Y'", "T'", "|", "S'", "R'"]
    },
    "tI1_noinv": {
        # Tetragonal body-centered without inversion (I-4)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → X
            [0.0, 0.0, 0.5, -0.5, 0.5, 0.5],             # X → M
            [-0.5, 0.5, 0.5, 0.0, 0.0, 0.0],             # M → Γ
            [0.0, 0.0, 0.0, 0.473721, 0.473721, -0.473721], # Γ → Z
            [-0.473721, 0.526279, 0.473721, -0.5, 0.5, 0.5], # Z₀ → M
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25],           # X → P
            [0.25, 0.25, 0.25, 0.0, 0.5, 0.0],           # P → N
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],              # N → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → X'
            [0.0, 0.0, -0.5, 0.5, -0.5, -0.5],           # X' → M'
            [0.5, -0.5, -0.5, 0.0, 0.0, 0.0],            # M' → Γ
            [0.0, 0.0, 0.0, -0.473721, -0.473721, 0.473721], # Γ → Z'
            [0.473721, -0.526279, -0.473721, 0.5, -0.5, -0.5], # Z₀' → M'
            [0.0, 0.0, -0.5, -0.25, -0.25, -0.25],       # X' → P'
            [-0.25, -0.25, -0.25, 0.0, -0.5, 0.0],       # P' → N'
            [0.0, -0.5, 0.0, 0.0, 0.0, 0.0]              # N' → Γ
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "Z", "|", "Z_0", "M", "|", "X", "P", "N", "GAMMA", "X'", "M'", "GAMMA", "Z'", "|", "Z_0'", "M'", "|", "X'", "P'", "N'", "GAMMA"]
    },
    "tI2_noinv": {
        # Tetragonal body-centered without inversion (I4mm)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],              # Γ → X
            [0.0, 0.0, 0.5, 0.25, 0.25, 0.25],           # X → P
            [0.25, 0.25, 0.25, 0.0, 0.5, 0.0],           # P → N
            [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],              # N → Γ
            [0.0, 0.0, 0.0, 0.5, 0.5, -0.5],             # Γ → M
            [0.5, 0.5, -0.5, 0.346320, 0.653680, -0.346320], # M → S
            [-0.346320, 0.346320, 0.346320, 0.0, 0.0, 0.0], # S₀ → Γ
            [0.0, 0.0, 0.5, -0.192640, 0.192640, 0.5],   # X → R
            [0.5, 0.5, -0.192640, 0.5, 0.5, -0.5],       # G → M
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],             # Γ → X'
            [0.0, 0.0, -0.5, -0.25, -0.25, -0.25],       # X' → P'
            [-0.25, -0.25, -0.25, 0.0, -0.5, 0.0],       # P' → N'
            [0.0, -0.5, 0.0, 0.0, 0.0, 0.0],             # N' → Γ
            [0.0, 0.0, 0.0, -0.5, -0.5, 0.5],            # Γ → M'
            [-0.5, -0.5, 0.5, -0.346320, -0.653680, 0.346320], # M' → S'
            [0.346320, -0.346320, -0.346320, 0.0, 0.0, 0.0], # S₀' → Γ
            [0.0, 0.0, -0.5, 0.192640, -0.192640, -0.5], # X' → R'
            [-0.5, -0.5, 0.192640, -0.5, -0.5, 0.5]      # G' → M'
        ],
        "labels": ["GAMMA", "X", "P", "N", "GAMMA", "M", "S", "|", "S_0", "GAMMA", "|", "X", "R", "|", "G", "M", "|", "GAMMA", "X'", "P'", "N'", "GAMMA", "M'", "S'", "|", "S_0'", "GAMMA", "|", "X'", "R'", "|", "G'", "M'"]
    },
    "tP1_noinv": {
        # Tetragonal primitive without inversion (P-4m2)
        "segments": [
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],      # Γ → X
            [0.0, 0.5, 0.0, 0.5, 0.5, 0.0],      # X → M
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],      # M → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],      # Γ → Z
            [0.0, 0.0, 0.5, 0.0, 0.5, 0.5],      # Z → R
            [0.0, 0.5, 0.5, 0.5, 0.5, 0.5],      # R → A
            [0.5, 0.5, 0.5, 0.0, 0.0, 0.5],      # A → Z
            [0.0, 0.5, 0.0, 0.0, 0.5, 0.5],      # X → R
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.5],      # M → A
            [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],     # Γ → X'
            [0.0, -0.5, 0.0, -0.5, -0.5, 0.0],   # X' → M'
            [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0],    # M' → Γ
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],     # Γ → Z'
            [0.0, 0.0, -0.5, 0.0, -0.5, -0.5],   # Z' → R'
            [0.0, -0.5, -0.5, -0.5, -0.5, -0.5], # R' → A'
            [-0.5, -0.5, -0.5, 0.0, 0.0, -0.5],  # A' → Z'
            [0.0, -0.5, 0.0, 0.0, -0.5, -0.5],   # X' → R'
            [-0.5, -0.5, 0.0, -0.5, -0.5, -0.5]  # M' → A'
        ],
        "labels": ["GAMMA", "X", "M", "GAMMA", "Z", "R", "A", "Z", "|", "X", "R", "|", "M", "A", "|", "GAMMA", "X'", "M'", "GAMMA", "Z'", "R'", "A'", "Z'", "|", "X'", "R'", "|", "M'", "A'"]
    }
}


# The static oA entries are SeeK-path's numbers: fractions of the reciprocal
# vectors of SeeK-path's A-centered primitive cell (0, b/2, -c/2),
# (0, b/2, c/2), (a, 0, 0). BAND reads them as fractions of the reciprocal
# vectors of CRYSTAL's primitive cell, a, (0, b/2, c/2), (0, -b/2, c/2)
# (CRYSTAL23 manual p.309 and Appendix A.5). SeeK-path's cell is N times
# CRYSTAL's with N = [[0,0,-1],[0,1,0],[1,0,0]], and a point f_sp is
# N^-1 f_sp = N^T f_sp in CRYSTAL's basis (see seekpath_interface).
OA_SEEKPATH_TO_CRYSTAL = ((0, 0, 1), (0, 1, 0), (-1, 0, 0))

# The parameter of the lattice-dependent oA points (SeeK-path's
# hpkot/band_path_data/oA1, oA2 k_vector_parameters.txt) and the value the
# static entries were written with.
OA_STATIC_PARAMETER = {"oA1": 0.276078, "oA2": 0.335185}


def oa_parameter(variant: str, b: float, c: float) -> float:
    """SeeK-path's oA parameter: (1 + b^2/c^2)/4 for oA1, (1 + c^2/b^2)/4 for oA2."""
    return (1 + b * b / (c * c)) / 4 if variant == "oA1" else (1 + c * c / (b * b)) / 4


def static_oa_segments(lookup_key: str, segments: List[List[float]],
                       b: Optional[float] = None, c: Optional[float] = None) -> List[List[float]]:
    """A static oA path in CRYSTAL's reciprocal basis.

    With the conventional b and c the lattice-dependent points take this
    cell's parameter (to six decimals, as the entries are written) in place
    of the one the entry was written for; the points are then moved from
    SeeK-path's basis to CRYSTAL's.
    """
    variant = lookup_key[:3]
    old = OA_STATIC_PARAMETER[variant]
    new = round(oa_parameter(variant, b, c), 6) if b and c else old
    m = OA_SEEKPATH_TO_CRYSTAL
    out = []
    for seg in segments:
        ends = []
        for point in (seg[:3], seg[3:]):
            point = [(1 if v > 0 else -1) * new if abs(abs(v) - old) < 1e-9 else
                     (1 if v > 0 else -1) * round(1 - new, 6) if abs(abs(v) - (1 - old)) < 1e-9 else v
                     for v in point]
            moved = [sum(m[i][j] * point[j] for j in range(3)) for i in range(3)]
            ends += [0.0 if x == 0 else float(x) for x in moved]
        out.append(ends)
    return out


def parametric_static_segments(lookup_key: str, params: Dict[str, Any]
                               ) -> Tuple[Optional[List[List[float]]], Optional[str], Dict[str, Any]]:
    """A static entry's path with its lattice-dependent points for this cell.

    The entry's segments are rebuilt from its own label edges, each point
    evaluated for the conventional cell ``params`` with SeeK-path's (HPKOT)
    formulas and moved to CRYSTAL's reciprocal basis (hpkot_static). ISS is
    chosen as on the library route (seekpath_interface.choose_band_iss: the
    fixed points exact, the lattice-dependent ones moved to the nearest
    k/ISS with ISS at most 999, by less than half a k-point spacing where
    the cell allows it), so both routes write the same deck; the points are
    k/ISS, or six decimals should that choice fail. Returns (None, reason, {}) when the entry or the cell cannot be
    converted; the caller keeps the entry.
    """
    entry = seekpath_data[lookup_key]
    edges = _edges_of(entry.get("labels"))
    if not edges or len(edges) != len(entry["segments"]):
        return None, "its labels do not name its segments one to one", {}
    try:
        points, key = crystal_points(lookup_key, params, params.get('W'))
    except NotInHpkotSetting as exc:
        return None, str(exc), {}
    missing = sorted({label for edge in edges for label in edge if label not in points})
    if missing:
        return None, f"no definition for {', '.join(missing)}", {}

    info: Dict[str, Any] = {}
    try:
        try:
            from .seekpath_interface import choose_band_iss
        except ImportError:
            from .seekpath_interface import choose_band_iss
        centering = FAMILY_CENTRING[key[:2]]
        # The library route takes time reversal and has no primed copy; the
        # ISS is chosen on the same path (a primed point is -X and lands on
        # k/ISS with X).
        unprimed = [edge for edge in edges if not any(label.endswith("'") for label in edge)]
        path_result = {
            'point_coords': {label: points[label] for edge in unprimed for label in edge},
            'path': unprimed,
            'bravais_lattice_extended': key,
            'reciprocal_primitive_lattice': crystal_reciprocal(params, centering, params.get('W')),
        }
        iss, shift = choose_band_iss(path_result, parametric_names(key))
        info = {'shrink_factor': int(iss), 'max_point_shift': shift}
    except Exception:  # noqa: BLE001 - keep the six-decimal points
        info = {}

    def written(label):
        if info:
            return [0.0 if v == 0 else v / info['shrink_factor']
                    for v in (int(round(x * info['shrink_factor'])) for x in points[label])]
        return [0.0 if abs(x) < 5e-7 else round(x, 6) for x in points[label]]
    return [written(a) + written(b) for a, b in edges], None, info


def is_slab_output(out_file: Optional[str]) -> bool:
    """True when a CRYSTAL output is a SLAB (2D) calculation (the one CRYSTAL
    reader's 2); False when the file cannot be read."""
    if not out_file:
        return False
    return _dimensionality.of_output(out_file)[0] == 2


def _edges_of(labels: Optional[List[str]]) -> Optional[List[Tuple[str, str]]]:
    if not labels:
        return None
    return [(a, b) for a, b in zip(labels, labels[1:]) if '|' not in (a, b)]


def in_plane_path(segments: List[List[float]],
                  labels: Optional[List[str]] = None) -> Tuple[List[List[float]], Optional[List[str]]]:
    """Keep the segments of a band path that lie in the plane of a slab.

    A slab is periodic in a and b only; CRYSTAL23 BAND (manual p.310, note 3)
    takes the third coordinates I3, J3 of every segment as zero in 2D. A 3D
    path's segments with an end off the kz = 0 plane are dropped, and the
    kept ones keep their order. ``labels`` (a path broken by "|", one edge
    per segment) is cut the same way; None is returned for it when it does
    not name the segments one to one.
    """
    keep = [abs(seg[2]) < 1e-9 and abs(seg[5]) < 1e-9 for seg in segments]
    return _cut_path(segments, labels, keep)


def _cut_path(segments: List[List[float]], labels: Optional[List[str]],
              keep: List[bool]) -> Tuple[List[List[float]], Optional[List[str]]]:
    """The segments with ``keep`` true, and ``labels`` cut the same way (None
    when they do not name the segments one to one)."""
    kept = [seg for seg, k in zip(segments, keep) if k]
    edges = _edges_of(labels)
    if edges is None or len(edges) != len(segments):
        return kept, None
    out: List[str] = []
    prev = None
    for (a, b), seg, k in zip(edges, segments, keep):
        if not k:
            continue
        if prev is not None and prev[0] == a and list(prev[1]) == list(seg[:3]):
            out.append(b)
        else:
            if out:
                out.append('|')
            out += [a, b]
        prev = (b, seg[3:])
    return kept, out


def time_reversal_holds(out_file: Optional[str]) -> bool:
    """True unless the parent is a two-component SCF (its .out, or the
    TWOCOMPON block of the .d12 beside it): spin-orbit coupling or
    noncollinear spins can break time reversal, so -k is then not k."""
    if not out_file:
        return True
    from mace.utils.calc_detection import is_two_component_deck, is_two_component_output
    try:
        if is_two_component_output(Path(out_file).read_text(errors="ignore")):
            return False
        deck = Path(out_file).with_suffix(".d12")
        return not (deck.is_file() and is_two_component_deck(deck.read_text(errors="ignore")))
    except (OSError, ValueError):
        return True


def time_reversal_half(segments: List[List[float]],
                       labels: Optional[List[str]] = None) -> Tuple[List[List[float]], Optional[List[str]]]:
    """A path without the time-reversal copies of its segments.

    The static paths of a group without inversion carry, after the path, the
    copy of every segment at -k (its points primed: GAMMA-X-|-...-|-GAMMA-X'-
    ...), which SeeK-path adds only without time reversal. With time
    reversal E(k) = E(-k), so a segment whose -k copy (either direction)
    is already in the path is dropped; ``labels`` are cut the same way.
    """
    kept: List[List[float]] = []
    keep = []
    for seg in segments:
        neg = [-x for x in seg]
        copies = (neg, neg[3:] + neg[:3])
        dup = any(all(abs(a - b) < 1e-9 for a, b in zip(c, k)) for c in copies for k in kept)
        keep.append(not dup)
        if not dup:
            kept.append(seg)
    return _cut_path(segments, labels, keep)


def chain_path_in_zone(segments: List[List[float]], shrink: int) -> List[List[float]]:
    """A polymer's along-chain segments (in 1/``shrink`` units), or [] when one
    leaves the chain's zone: its k1 runs from 0 to 1/2 (X), and a k1 beyond
    1/2 is a point of the next zone (SeeK-path's path of a 3D box can end at
    k1 = 1, the next Gamma, when its primitive cell is shorter than the
    chain's: "0 0 0  4 0 0" at ISS 4)."""
    if not shrink or any(abs(seg[i]) > shrink / 2 + 1e-9 for seg in segments for i in (0, 3)):
        return []
    return segments


def on_chain_path(segments: List[List[float]]) -> List[List[float]]:
    """Keep the segments of a band path that run along a polymer's chain.

    A polymer is periodic in a only; CRYSTAL23 BAND (manual p.310, note 3)
    takes I2, I3, J2 and J3 as zero in 1D. Measured on CRYSTAL23: a path
    with them nonzero runs, but points go only where k1 changes (a 3D
    triclinic path became five copies of Gamma-X). Segments with an end off
    the chain axis, or no k1 change, are dropped.
    """
    return [seg for seg in segments
            if all(abs(seg[i]) < 1e-9 for i in (1, 2, 4, 5)) and abs(seg[0] - seg[3]) > 1e-9]


# Gamma -> X = (1/2, 0, 0) along the chain, ISS 2: the polymer BAND path
# CRYSTAL23 ran for rod groups 1, 4 and 28 ("LINE 1 ( 0.00 0.00 0.00:
# 0.50 0.00 0.00)"). A polymer takes no label records (FORMAT ERROR).
CHAIN_PATH_SEGMENTS = [[0, 0, 0, 1, 0, 0]]
CHAIN_PATH_SHRINK = 2
CHAIN_PATH_LABELS = ["GAMMA", "X"]


def in_plane_labels(labels: List[str], space_group: int, lattice_type: str) -> List[str]:
    """Label path (CRYSTAL Tables 14.1-14.2 names) cut to its kz = 0 edges.

    Edges whose labels have no table coordinates are kept as they are.
    """
    out: List[str] = []
    for a, b in _edges_of(labels) or []:
        coords = get_kpoint_coordinates_from_labels([a, b], space_group, lattice_type)
        if coords and (abs(coords[0][2]) > 1e-9 or abs(coords[0][5]) > 1e-9):
            continue
        if out and out[-1] == a:
            out.append(b)
        else:
            if out:
                out.append('|')
            out += [a, b]
    return out


def extract_lattice_parameters_from_output(out_file: str) -> Optional[Dict[str, Any]]:
    """Extract lattice parameters from CRYSTAL output file.

    The conventional cell: after a 3D optimization the CRYSTALLOGRAPHIC
    CELL printed with the last FINAL OPTIMIZED GEOMETRY (its primitive
    cell for a primitive lattice, which prints none), otherwise the
    conventional cell of the input echo, as before. The printed
    PRIMITIVE-CRYSTALLOGRAPHIC transformation W of that geometry ('W',
    rows A_conv = W^T A_prim) and a SUPERCEL expansion matrix ('expansion',
    A_super = E A_prim) are added when the output prints them.

    Args:
        out_file: Path to CRYSTAL output file

    Returns:
        Dictionary with keys: a, b, c, alpha, beta, gamma (and W,
        expansion when printed) or None if extraction fails
    """
    if not out_file or not Path(out_file).exists():
        return None

    try:
        with open(out_file, 'r') as f:
            content = f.read()
    except Exception:
        return None

    block = None
    lines = None
    if _geometry_blocks is not None:
        lines = content.split('\n')
        block, which = select_geometry_block(_geometry_blocks(lines), lines)
        # An optimized SUPERCEL cell (a defect supercell, say) has no
        # crystallographic cell of its own: its final block is the
        # supercell, with the input echo's space group. The path is the
        # host's, given in the supercell's basis by its expansion, as for
        # any SUPERCEL output (below).
        if (which in ('final', 'last') and _final_dimensionality(lines, block['line']) == 3
                and expansion_before(lines, block['line']) is None):
            conventional = block['conventional']
            if conventional is None and block['W'] is None:
                conventional = block['params']
            if conventional is not None:
                params = dict(conventional)
                if block['W'] is not None:
                    params['W'] = block['W'].tolist()
                return params

    try:
        # Look for lattice parameters section
        params_match = re.search(
            r'LATTICE PARAMETERS.*?\n\s*A\s+B\s+C\s+ALPHA\s+BETA\s+GAMMA.*?\n\s*'
            r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',
            content, re.DOTALL | re.IGNORECASE
        )

        if params_match:
            params = {
                'a': float(params_match.group(1)),
                'b': float(params_match.group(2)),
                'c': float(params_match.group(3)),
                'alpha': float(params_match.group(4)),
                'beta': float(params_match.group(5)),
                'gamma': float(params_match.group(6))
            }
            if block is not None:
                if block['W'] is not None:
                    params['W'] = block['W'].tolist()
                expansion = expansion_before(lines, block['line'])
                if expansion is not None:
                    params['expansion'] = expansion.tolist()
            return params

    except Exception:
        pass

    return None


def _final_dimensionality(lines: List[str], block_line: int) -> Optional[int]:
    """Dimensionality on the FINAL OPTIMIZED GEOMETRY line heading a block;
    for an optimization step's block (no such line), the run's own, on its
    GEOMETRY FOR WAVE FUNCTION line."""
    for j in range(block_line - 1, max(-1, block_line - 7), -1):
        if 'FINAL OPTIMIZED GEOMETRY' in lines[j]:
            match = _dimensionality.LINE.search(lines[j])
            return int(match.group(1)) if match else None
    for line in lines[:block_line]:
        if 'GEOMETRY FOR WAVE FUNCTION' in line:
            match = _dimensionality.LINE.search(line)
            return int(match.group(1)) if match else None
    return None


def hexagonal_axes(params: Dict[str, Any]) -> Dict[str, Any]:
    """A rhombohedral cell given in rhombohedral axes, in hexagonal axes.

    CRYSTAL echoes an R lattice input in rhombohedral axes (IFHR = 1) as a
    "CONVENTIONAL CELL" with a = b = c and alpha = beta = gamma (measured on
    CRYSTAL23); the hR variant and SeeK-path's parameters are written for
    the hexagonal axes: a_h = 2 a sin(alpha/2), c_h = a sqrt(3 (1 + 2 cos alpha)).
    Other cells are returned unchanged.
    """
    a, b, c = params['a'], params['b'], params['c']
    alpha, beta, gamma = params['alpha'], params['beta'], params['gamma']
    if not (abs(a - b) < 1e-4 and abs(b - c) < 1e-4 and abs(alpha - beta) < 1e-3
            and abs(beta - gamma) < 1e-3 and abs(alpha - 90.0) > 1e-3):
        return params
    rad = np.radians(alpha)
    out = dict(params)
    out.update({'a': 2 * a * np.sin(rad / 2), 'b': 2 * a * np.sin(rad / 2),
                'c': a * np.sqrt(3 * (1 + 2 * np.cos(rad))),
                'alpha': 90.0, 'beta': 90.0, 'gamma': 120.0})
    return out


def static_cell_parameters(out_file: Optional[str], lattice_type: str) -> Optional[Dict[str, Any]]:
    """The conventional cell the static route uses, read once for path and labels."""
    if not out_file:
        return None
    params = extract_lattice_parameters_from_output(out_file)
    if params and normalize_lattice_type(lattice_type) == 'R':
        params = hexagonal_axes(params)
    return params


def expand_segments(segments: List[List[float]], expansion) -> List[List[float]]:
    """Points in the primitive cell's reciprocal basis, in the supercell's.

    The supercell vectors are E times the primitive ones (rows, as CRYSTAL
    prints E1, E2, E3), so a point's fractions are f_super = E f_prim.
    """
    e = np.array(expansion, dtype=float)
    out = []
    for seg in segments:
        ends = []
        for point in (seg[:3], seg[3:]):
            f = e @ np.array(point, dtype=float)
            ends += [0.0 if abs(x) < 1e-12 else round(float(x), 6) for x in f]
        out.append(ends)
    return out


def _library_to_primitive(segments: List[List[float]], kpath_info: Dict[str, Any]) -> List[List[float]]:
    """Library segments in a supercell's basis, back in the primitive cell's.

    f_prim = E^-1 f_super. The ends stay exact: with ISS the library's and
    E^-1 = adj(E)/det(E), each end is an integer over ISS |det E|, reduced
    by the common divisor; kpath_info['shrink_factor'] becomes that ISS.
    """
    from math import gcd
    e = np.array(kpath_info['expansion'], dtype=float)
    det = int(round(np.linalg.det(e)))
    adj = np.round(np.linalg.inv(e) * det).astype(int)
    iss = int(kpath_info.get('shrink_factor', 16))
    ints = []
    for seg in segments:
        row = []
        for point in (seg[:3], seg[3:]):
            k = np.round(np.array(point) * iss).astype(int)
            row += [int(v) for v in (adj @ k) * (1 if det > 0 else -1)]
        ints.append(row)
    new_iss = iss * abs(det)
    divisor = new_iss
    for row in ints:
        for v in row:
            divisor = gcd(divisor, abs(v))
    new_iss //= divisor
    kpath_info['shrink_factor'] = new_iss
    kpath_info['supercell'] = 'none'
    kpath_info.pop('expansion', None)
    return [[v // divisor / new_iss for v in row] for row in ints]


def has_inversion_symmetry(space_group: int) -> bool:
    """Quick check if space group has inversion symmetry based on space group number."""
    return space_group in CENTROSYMMETRIC_SPACE_GROUPS


def detect_inversion_from_crystal_output(output_file: str) -> Tuple[bool, str]:
    """Parse CRYSTAL output to determine inversion symmetry.
    
    Returns:
        (has_inversion, detection_method)
    """
    try:
        with open(output_file, 'r') as f:
            content = f.read()
        
        # Method 1: Explicit centrosymmetric statement
        if 'SPACE GROUP (CENTROSYMMETRIC)' in content:
            return True, 'explicit_centrosymmetric'
        
        # Method 2: Check symmetry operators for inversion. Each row of the
        # SYMMOPS table is "V INV", the nine rotation-matrix elements row by
        # row, then three translators (CRYSTAL23 manual p. 387). An operator
        # is an inversion - about the origin or, with a translator, about
        # another point - exactly when its rotation part is -I. A 2-fold axis
        # along z starts with the same two rows, so the rows must be read in
        # full. The table lists the whole group, so no -I in it means none.
        symmop_section = re.search(
            r'SYMMOPS.*?V\s+INV.*?\n(.*?)(?=\n\s*\n|\Z)',
            content, re.DOTALL
        )
        if symmop_section:
            n_ops = 0
            for op in symmop_section.group(1).split('\n'):
                fields = op.split()
                if len(fields) != 14:
                    continue
                try:
                    rotation = [float(v) for v in fields[2:11]]
                except ValueError:
                    continue
                n_ops += 1
                if all(abs(rotation[i] - (-1.0 if i in (0, 4, 8) else 0.0)) < 1e-3
                       for i in range(9)):
                    return True, 'inversion_operator'
            if n_ops:
                return False, 'no_inversion_operator'

        # Method 3: Space group number, where the output prints one
        # ("CORRESPONDING SPACE GROUP N.  47" for a slab). A 3D output names
        # the group by symbol only, and a digit inside a symbol ("P N N 2")
        # is not a space group number.
        sg_match = re.search(r'SPACE GROUP\s+N[Oo]?\.\s*(\d+)', content)
        if sg_match:
            sg_num = int(sg_match.group(1))
            if sg_num in CENTROSYMMETRIC_SPACE_GROUPS:
                return True, 'space_group_number'
            else:
                return False, 'space_group_number'
        
        return False, 'unknown'
        
    except Exception:
        return False, 'file_error'


def get_seekpath_full_kpath(space_group: int, lattice_type: str, out_file: Optional[str] = None,
                            cell: str = "computed") -> Tuple[List[List[float]], Dict[str, Any]]:
    """Get comprehensive SeeK-path k-paths with extended Bravais lattice notation.

    Based on SeeK-path (https://seekpath.materialscloud.io/)
    These paths include extended Bravais lattice symbols and primed points for
    non-centrosymmetric groups.

    With an output file of a 3D cell the path comes from the seekpath library
    (a required dependency), which handles the lattice-dependent points in
    CRYSTAL's basis; without seekpath this raises SeekpathRequired unless the
    static path was asked for (static_kpath_requested). A slab, or a call
    without an output file, takes the static seekpath_data path, and so does
    a polymer without seekpath (its path is cut to the chain axis).

    Args:
        space_group: Space group number
        lattice_type: Lattice type (P, C, F, I, R, etc.)
        out_file: Optional CRYSTAL output file to extract cell parameters
        cell: "computed" (default) gives the path in the reciprocal basis of
            the cell the output computed - a SUPERCEL output's supercell, as
            its fort.9 holds; "primitive" in that of the primitive cell the
            supercell was made from (opt2d12, whose child deck is written in
            the input space group's cell)

    Returns:
        Tuple of (segments, kpath_info) where:
            segments: List of k-path segments as fractional coordinates
            kpath_info: Dict with inversion symmetry and source information
    """

    # A slab's path stays in its plane (manual p.310, BAND note 3: I3, J3 are
    # zero in 2D). The seekpath library is not used for a slab: it
    # standardizes the slab's 3D box and can turn the vacuum axis into a or b
    # (an oblique slab becomes mP with b along the normal), so its
    # coordinates would not be in CRYSTAL's slab cell. The static path of the
    # corresponding space group is, and is cut to its kz = 0 segments.
    slab = is_slab_output(out_file)
    # A 3D cell from an output needs seekpath unless the static path was asked for
    require_seekpath_for(out_file)
    three_d = output_dimensionality(out_file) == 3

    # Try to use the accurate seekpath library if available and output file provided
    if (SEEKPATH_LIBRARY_AVAILABLE and out_file and get_accurate_bandpath is not None and not slab
            and not stand_in_kpath()):
        try:
            segments, labels, kpath_info = get_accurate_bandpath(out_file)

            # Convert segments from integer scaled coordinates to fractional
            # get_accurate_bandpath returns segments already scaled by shrink_factor
            # We need to convert back to fractional for compatibility
            shrink = kpath_info.get('shrink_factor', 16)
            fractional_segments = []
            for seg in segments:
                fractional_seg = [
                    seg[0] / shrink, seg[1] / shrink, seg[2] / shrink,
                    seg[3] / shrink, seg[4] / shrink, seg[5] / shrink
                ]
                fractional_segments.append(fractional_seg)

            kpath_info['source'] = 'seekpath_library'
            kpath_info['labels'] = labels  # Include labels for reference
            if cell == "primitive" and kpath_info.get('expansion') is not None:
                fractional_segments = _library_to_primitive(fractional_segments, kpath_info)

            print(f"  Using seekpath library: {kpath_info.get('bravais_lattice_extended', 'unknown')} "
                  f"({'centrosymmetric' if kpath_info.get('has_inversion', True) else 'non-centrosymmetric'})")

            return fractional_segments, kpath_info

        except Exception as e:
            _seekpath_library_failed(out_file, e)

    # Fallback to static seekpath_data dictionary
    # (Note: This is only accurate for cubic lattices; non-cubic have parametric k-points)

    # Try to extract lattice parameters if output file provided
    lattice_params = None
    has_inversion = has_inversion_symmetry(space_group)  # Default from space group

    if out_file:
        lattice_params = static_cell_parameters(out_file, lattice_type)

        # Detect inversion from output file
        detected_inv, method = detect_inversion_from_crystal_output(out_file)
        if method != 'unknown' and method != 'file_error':
            has_inversion = detected_inv
            print(f"  Detected {'centrosymmetric' if has_inversion else 'non-centrosymmetric'} "
                  f"structure via {method}")
    # A SUPERCEL output's fort.9 holds the supercell; the static paths are in
    # the primitive cell's basis (a slab's expansion is 2D and not used)
    expansion = None
    if lattice_params and lattice_params.get('expansion') is not None and not slab:
        expansion = lattice_params['expansion']

    # Get extended Bravais symbol with cell parameters if available
    if lattice_params:
        ext_bravais = get_extended_bravais(
            space_group, lattice_type,
            lattice_params['a'], lattice_params['b'], lattice_params['c'],
            lattice_params['alpha'], lattice_params['beta'], lattice_params['gamma']
        )
    else:
        ext_bravais = get_extended_bravais(space_group, lattice_type)

    # Select appropriate k-path based on inversion
    if has_inversion:
        lookup_key = ext_bravais  # Use base version for centrosymmetric
    else:
        lookup_key = f"{ext_bravais}_noinv"  # Use non-inversion version
        if lookup_key not in seekpath_data:
            print(f"  WARNING: Non-centrosymmetric path not available for {ext_bravais}")
            print("  Using centrosymmetric path (may miss important features)")
            lookup_key = ext_bravais

    # Prepare k-path info dictionary
    kpath_info = {
        "has_inversion": has_inversion,
        "extended_bravais": ext_bravais,
        "lookup_key": lookup_key,
        "source": "seekpath_data"
    }
    if slab:
        kpath_info["in_plane"] = True
        print("  SeeK-path is not used for a slab (it would standardize the vacuum axis; "
              "manual p.310 note 3): the static in-plane path is used.")
    if expansion is not None:
        if cell == "primitive":
            expansion = None
        else:
            kpath_info["expansion"] = expansion
            print("  Note: the output computed a supercell (SUPERCEL); the path is given "
                  "in the supercell's reciprocal basis")

    def in_cell(segments):
        return expand_segments(segments, expansion) if expansion is not None else segments

    # Installing seekpath matters only for a 3D cell (a slab never uses it,
    # a polymer's path is cut to its chain axis)
    install_hint = three_d and not _seekpath_usable()
    if install_hint and out_file:
        print(f"  Note: static HPKOT k-path used, as asked (--static-kpath / "
              f"{STATIC_KPATH_ENV}=1); seekpath is not installed.")

    # Lattice-dependent points for this cell, where SeeK-path's formulas
    # apply to CRYSTAL's conventional cell (hpkot_static)
    converted, refusal = None, None
    if (lattice_params and not slab and lookup_key in seekpath_data
            and hpkot_key(lookup_key) is not None):
        converted, refusal, iss_info = parametric_static_segments(lookup_key, lattice_params)
    if converted is not None:
        kpath_info["source"] = "seekpath_data_parametric"
        kpath_info.update(iss_info)
        print(f"  Note: lattice-dependent points of the static {lookup_key} path computed for "
              f"this cell (SeeK-path's HPKOT formulas), in CRYSTAL's reciprocal basis")

    # Warn about static data limitations for non-cubic
    if converted is None and not ext_bravais.startswith('c'):
        print(f"  Note: Using static seekpath_data for {ext_bravais}."
              + (" Install 'seekpath' library for accurate parametric k-points."
                 if install_hint else ""))
    # The static entries are SeeK-path's numbers, in the reciprocal basis of
    # SeeK-path's standard cell. For these lattices that cell is not fixed by
    # CRYSTAL's (SeeK-path reorders or reduces the axes, or picks other
    # centering vectors), so the points can carry other points' names or sit
    # off the special points. The oA entries are moved to CRYSTAL's basis
    # (static_oa_segments); the others cannot be without the structure.
    if converted is None and lookup_key[:2] in ('aP', 'mP', 'mS', 'mC', 'oP', 'oS', 'oC', 'oF', 'oI'):
        print(f"  WARNING: the static {lookup_key} path is given in SeeK-path's standard cell, "
              f"which can differ from CRYSTAL's primitive cell for this lattice (axis order, "
              f"reduction, centering vectors); its labels may then name other points."
              + (" Install the 'seekpath' library for a path in CRYSTAL's cell."
                 if install_hint else ""))
    if refusal:
        print(f"  WARNING: the lattice-dependent points of the static {lookup_key} path are "
              f"not computed for this cell ({refusal}); they are the values the entry "
              f"was written for.")

    # Get path data if available
    if converted is not None:
        return in_cell(converted), kpath_info
    if lookup_key in seekpath_data:
        segments = seekpath_data[lookup_key]["segments"]
        if lookup_key[:3] in OA_STATIC_PARAMETER:
            segments = static_oa_segments(
                lookup_key, segments,
                lattice_params['b'] if lattice_params else None,
                lattice_params['c'] if lattice_params else None)
        if slab:
            segments = in_plane_path(segments)[0]
            if not has_inversion and time_reversal_holds(out_file):
                segments = time_reversal_half(segments)[0]
                kpath_info["time_reversal"] = True
            return segments, kpath_info
        return in_cell(segments), kpath_info
    else:
        # Fallback to literature path first
        print(f"\nSeeK-path data not available for {lookup_key}")

        # Try literature path vectors
        lit_segments = get_literature_kpath_vectors(space_group, lattice_type)
        if lit_segments:
            print("Using literature k-path (Setyawan & Curtarolo 2010) instead")
            kpath_info["source"] = "literature"
            return (in_plane_path(lit_segments)[0] if slab else in_cell(lit_segments)), kpath_info

        # If no literature path, fall back to standard path
        print("Using standard path instead")
        kpath_info["source"] = "default"
        segments = get_kpoint_coordinates_from_labels(
            get_band_path_from_symmetry(space_group, lattice_type),
            space_group, lattice_type
        )
        return (in_plane_path(segments)[0] if slab else in_cell(segments)), kpath_info

def unicode_to_ascii_kpoint(label: str) -> str:
    """Convert Unicode k-point labels to ASCII equivalents for CRYSTAL compatibility.

    Note: We use GAMMA instead of G for the zone center to avoid collision with
    the parametric 'G' point that exists in tI2 and mC2 Bravais lattices.
    This is consistent with other Greek letters (SIGMA, LAMBDA, DELTA).
    """
    # Common conversions
    # Note: Γ -> GAMMA (not G) to avoid collision with parametric G point in tI2/mC2
    conversions = {
        "Γ": "GAMMA",
        "Σ": "SIGMA",
        "Λ": "LAMBDA",
        "Δ": "DELTA",
        "Ξ": "XI",
        "Π": "PI",
        "∑": "SIGMA",
        "λ": "LAMBDA",
        "δ": "DELTA",
        "ξ": "XI",
        "π": "PI",
        # Add primed versions
        "Γ'": "GAMMA'",
        "Σ'": "SIGMA'",
        "Λ'": "LAMBDA'",
        "Δ'": "DELTA'",
        # Subscripts become regular numbers
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
    }
    
    result = label
    for unicode_char, ascii_char in conversions.items():
        result = result.replace(unicode_char, ascii_char)
    
    return result

def get_seekpath_labels(space_group: int, lattice_type: str, out_file: Optional[str] = None) -> List[str]:
    """Get the k-point labels for SeeK-path.

    Returns the high-symmetry point labels for the SeeK-path including
    discontinuity markers (|).

    The labels come from where get_seekpath_full_kpath takes the path: the
    seekpath library for a 3D cell read from an output file (SeekpathRequired
    without it, unless the static path was asked for), the static
    seekpath_data dictionary otherwise.

    Args:
        space_group: Space group number
        lattice_type: Lattice type (P, C, F, I, R, etc.)
        out_file: Optional CRYSTAL output file to extract cell parameters

    Returns:
        List of k-point labels with '|' markers for discontinuities
    """

    # A slab gets the static path cut to its plane, as in
    # get_seekpath_full_kpath, so the labels name the segments written.
    slab = is_slab_output(out_file)
    require_seekpath_for(out_file)

    # Try to use the accurate seekpath library if available and output file provided
    if (SEEKPATH_LIBRARY_AVAILABLE and out_file and get_accurate_bandpath is not None and not slab
            and not stand_in_kpath()):
        try:
            segments, labels, kpath_info = get_accurate_bandpath(out_file)
            n_labels = len([l for l in labels if l != '|'])
            n_discontinuities = labels.count('|')
            print(f"  Using seekpath library labels: {n_labels} labels with {n_discontinuities} discontinuities")
            return labels
        except Exception as e:
            _seekpath_library_failed(out_file, e)

    # Fallback to static seekpath_data dictionary

    # Try to extract lattice parameters if output file provided
    lattice_params = None
    has_inversion = has_inversion_symmetry(space_group)  # Default from space group

    if out_file:
        lattice_params = static_cell_parameters(out_file, lattice_type)

        # Detect inversion from output file
        detected_inv, method = detect_inversion_from_crystal_output(out_file)
        if method != 'unknown' and method != 'file_error':
            has_inversion = detected_inv

    # Get extended Bravais symbol with cell parameters if available
    if lattice_params:
        ext_bravais = get_extended_bravais(
            space_group, lattice_type,
            lattice_params['a'], lattice_params['b'], lattice_params['c'],
            lattice_params['alpha'], lattice_params['beta'], lattice_params['gamma']
        )
    else:
        ext_bravais = get_extended_bravais(space_group, lattice_type)

    # Select appropriate k-path based on inversion
    if has_inversion:
        lookup_key = ext_bravais  # Use base version for centrosymmetric
    else:
        lookup_key = f"{ext_bravais}_noinv"  # Use non-inversion version
        if lookup_key not in seekpath_data:
            lookup_key = ext_bravais  # Fall back to centrosymmetric

    # Get path labels if available
    if lookup_key in seekpath_data and "labels" in seekpath_data[lookup_key]:
        labels = seekpath_data[lookup_key]["labels"]
        if slab:
            segments, labels = in_plane_path(seekpath_data[lookup_key]["segments"], labels)
            if not has_inversion and time_reversal_holds(out_file):
                labels = time_reversal_half(segments, labels)[1]
            labels = labels or []
        n_labels = len([l for l in labels if l != '|'])
        n_discontinuities = labels.count('|')
        print(f"  Using SeeK-path labels for '{lookup_key}': {n_labels} labels with {n_discontinuities} discontinuities")
        return labels
    else:
        # Fall back to literature path labels first
        print(f"  WARNING: SeeK-path data not found for lookup_key='{lookup_key}'")
        print(f"     Available keys: {list(seekpath_data.keys())[:5]}... ({len(seekpath_data)} total)")
        print(f"     Falling back to literature path (loses primed labels and proper discontinuities!)")
        return get_literature_path_labels(space_group, lattice_type)


# Band structure templates for different crystal systems
# These are the .band template files referenced in create_band_d3.py
BAND_TEMPLATES = {
    "cubic": {
        "name": "cubic",
        "description": "Simple cubic lattice",
        "path": ["M", "GAMMA", "R", "X", "GAMMA"],
        "shrink": 0,
        "npoints": 500,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "cubic2": {
        "name": "cubic2", 
        "description": "Face-centered cubic",
        "path": ["X", "GAMMA", "L", "W", "GAMMA"],
        "shrink": 0,
        "npoints": 500,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "cubic3": {
        "name": "cubic3",
        "description": "Body-centered cubic",
        "path": ["H", "GAMMA", "P", "N", "GAMMA"],
        "shrink": 0,
        "npoints": 500,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "hexagonal": {
        "name": "hexagonal",
        "description": "Hexagonal lattice",
        "path": ["M", "GAMMA", "K", "A", "GAMMA", "L", "H", "GAMMA"],
        "shrink": 0,
        "npoints": 1000,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "hexagonal2": {
        "name": "hexagonal2",
        "description": "Rhombohedral lattice",
        "path": ["T", "GAMMA", "F", "L", "GAMMA"],
        "shrink": 0,
        "npoints": 500,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "tetragonal": {
        "name": "tetragonal",
        "description": "Simple tetragonal",
        "path": ["M", "GAMMA", "R", "A", "GAMMA", "X", "Z", "GAMMA"],
        "shrink": 0,
        "npoints": 1000,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "tetragonal2": {
        "name": "tetragonal2",
        "description": "Body-centered tetragonal",
        "path": ["M", "GAMMA", "P", "X", "GAMMA"],
        "shrink": 0,
        "npoints": 500,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "orthorhombic": {
        "name": "orthorhombic",
        "description": "Simple orthorhombic",
        "path": ["S", "GAMMA", "T", "U", "GAMMA", "R", "X", "GAMMA", "Y", "Z", "GAMMA"],
        "shrink": 0,
        "npoints": 1000,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "orthorhombic2": {
        "name": "orthorhombic2",
        "description": "Face-centered orthorhombic",
        "path": ["Z", "GAMMA", "Y", "T", "GAMMA"],
        "shrink": 0,
        "npoints": 400,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "orthorhombic3": {
        "name": "orthorhombic3",
        "description": "Base-centered orthorhombic (a)",
        "path": ["S", "GAMMA", "T", "R", "GAMMA", "Y", "Z", "GAMMA"],
        "shrink": 0,
        "npoints": 600,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "orthorhombic4": {
        "name": "orthorhombic4",
        "description": "Base-centered orthorhombic (c)",
        "path": ["S", "GAMMA", "T", "R", "GAMMA", "X", "W", "GAMMA"],
        "shrink": 0,
        "npoints": 600,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "monoclinic": {
        "name": "monoclinic",
        "description": "Simple monoclinic",
        "path": ["A", "GAMMA", "B", "C", "GAMMA", "D", "E", "GAMMA", "Y", "Z", "GAMMA"],
        "shrink": 0,
        "npoints": 1000,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "monoclinic2": {
        "name": "monoclinic2",
        "description": "Base-centered monoclinic",
        "path": ["A", "GAMMA", "Y", "M", "GAMMA"],
        "shrink": 0,
        "npoints": 400,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    },
    "triclinic": {
        "name": "triclinic",
        "description": "Triclinic lattice",
        "path": ["V", "Y", "GAMMA", "Z", "T", "R", "GAMMA", "X", "U", "GAMMA"],
        "shrink": 0,
        "npoints": 1000,
        "bands": [1, 8],
        "plot": True,
        "print_eig": False
    }
}