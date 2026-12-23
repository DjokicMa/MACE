#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRYSTAL Output to CIF Converter
------------------------------
Convert CRYSTAL17/23 output files to CIF format with support for all
dimensionalities (3D, 2D, 1D, 0D) and calculation types (OPT, SP, FREQ).

DESCRIPTION:
    This script extracts optimized geometries from CRYSTAL17/23 output files
    and converts them to CIF format. It intelligently selects the best geometry
    based on calculation type and handles all dimensionalities properly.

USAGE:
    1. Single file conversion:
       python CrystalOutToCif.py material.out

    2. Batch conversion (current directory):
       python CrystalOutToCif.py .

    3. Batch conversion (specific directory):
       python CrystalOutToCif.py /path/to/calculations/

    4. With custom options:
       python CrystalOutToCif.py . --output-dir cifs/ --include-metadata

    5. With symmetry verification (compares P1 vs symmetrized):
       python CrystalOutToCif.py . --preserve-symmetry --verify

AUTHOR:
    Marcus Djokic
    Institution: Michigan State University, Mendoza Group
    Date: December 2024
"""

import hashlib
import os
import sys
import argparse
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime


# Import from existing MACE infrastructure
from .d12_parsers import CrystalOutputParser
from .d12_constants import ATOMIC_NUMBER_TO_SYMBOL

# Calculation-type markers shared with the rest of MACE.
from mace.utils.calc_detection import is_optimization_output, is_frequency_output
from mace.utils import helpfmt

# Optional imports for symmetry verification
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import spglib
    SPGLIB_AVAILABLE = True
except ImportError:
    SPGLIB_AVAILABLE = False


#: a --preserve-symmetry CIF that does not read back to the output's atoms is not kept (F456-202): CRYSTAL printed
#: its coordinates in another setting than the standard one MACE writes the operators of, or heads a supercell or a
#: lowered symmetry with the parent's group
READ_BACK_REFUSED = ("the operators of space group {number} in its standard setting do not rebuild the output's atoms "
                     "from the coordinates CRYSTAL printed ({why}); no CIF written: convert it without "
                     "--preserve-symmetry (every atom of the primitive cell, in P1)")
#: the read-back check: each atom's distances to its neighbors within the cutoff (Angstrom; the round-1 corpus
#: sweep's), compared to this tolerance (Angstrom; the CIF's six decimals of a fraction are 1e-5 A in a 10 A cell)
READ_BACK_CUTOFF = 4.5
READ_BACK_TOL = 1e-3


#: a properties output in a folder converted by mace opt2cif (U-351)
SKIPPED = "skipped (a properties run has no geometry)"

#: a CIF beside its output that MACE has no record of writing and whose bytes differ from the new one (T-N12)
KEPT = ("{path} exists and MACE has no record of writing it: kept. Give --overwrite to replace it (once, for a CIF "
        "an earlier MACE wrote), or --output-dir DIR.")

#: a file of a folder's names held by another input (T-N9), or by nobody MACE knows of while two inputs want it
WRITTEN_FROM = "Note: {target} was written from {a}; {b} is written as {new}"
NOT_RECORDED = "Note: {target} exists and MACE has no record of what wrote it; {b} is written as {new}"


def folder_names(folder, shown, inputs, key, file_of, explicit=None):
    """The run name of every input one command writes into ``folder`` (``mace.core.names``; a file target).

    ``shown``: the folder as the user typed it. ``key(path)``: the stem the command writes today; ``file_of(run
    name)``: the file it writes for a run name (``<run name>.cif``). The files of that form the folder holds are the
    target's names: an entry of the folder's record names who wrote one (``owners``), a file with no entry is
    ``written`` (one input of its name replaces it, two or more are named apart). An input the record names as the
    writer of one of them runs under that name again. Returns ``(plan, notes)``: the T-N9 lines and the record's own
    note. ``ValueError`` (the reason) for a given name ``names.plan`` refuses."""
    from mace.core import names
    notes = []
    entries = names.record.read(folder)
    if entries == names.record.INVALID:
        notes.append(names.record.invalid_note(shown))
        entries = {}
    tail = file_of("")
    try:
        listed = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
    except OSError:
        listed = []
    present = {f[:-len(tail)]: f for f in listed if len(f) > len(tail) and f.lower().endswith(tail.lower())}
    by_fold = {names.fold(k): v for k, v in entries.items()}
    owners, written = {}, set()
    for run, f in present.items():
        entry = entries.get(f) or by_fold.get(names.fold(f))
        if entry is None:
            written.add(run)
        else:
            owners[run] = entry
    # an input that wrote one of these files runs under that name again: by its path first, then by its bytes
    named, digests = {}, {}

    def wrote(entry, path, by_bytes):
        if not by_bytes:
            return names._owns({"source": entry.get("source"), "folder": entry.get("folder")}, path)
        if path not in digests:
            h = hashlib.sha256()
            try:
                with open(path, "rb") as fh:
                    for block in iter(lambda: fh.read(1 << 20), b""):
                        h.update(block)
                digests[path] = h.hexdigest()
            except OSError:
                digests[path] = None
        return digests[path] is not None and entry.get("sha256") == digests[path]

    claimed = set()
    for by_bytes in (False, True):
        for run in sorted(owners):
            if run in claimed:
                continue
            mine = [p for p in inputs if p not in named and wrote(owners[run], p, by_bytes)]
            if len(mine) == 1:
                named[mine[0]] = run
                claimed.add(run)
    plan = names.plan(inputs, key=key, owners=owners, written=written, explicit=explicit,
                      named={p: run for p, run in named.items() if names.fold(run) != names.fold(key(p))})
    sizes = {}
    for row in plan.rows:
        sizes[row.key] = sizes.get(row.key, 0) + 1
    unrecorded = {names.fold(w) for w in written}
    for row in plan.rows:
        if row.run_name == row.name or row.why == names.WHY_USER:
            continue
        target = os.path.join(shown, file_of(row.name))
        new = os.path.join(shown, file_of(row.run_name))
        entry = next((v for k, v in owners.items() if names.fold(k) == row.key), None)
        if entry is not None:
            source = os.path.normpath(os.path.join(shown, entry["source"]))
            notes.append(WRITTEN_FROM.format(target=target, a=source, b=row.path, new=new))
        elif row.key in unrecorded and sizes[row.key] > 1:
            notes.append(NOT_RECORDED.format(target=target, b=row.path, new=new))
    return plan, notes


def _is_properties_run(out_file):
    """True for an output of CRYSTAL's properties program (BAND, DOSS, a charge or potential map, ...), as the
    output classifier reads it: such a run prints no geometry, so it is skipped, not failed."""
    from mace.codes.crystal.classify import determine_completed_subtype
    from mace.codes.crystal.detect import PROPERTY_CALC_TYPES
    try:
        with open(out_file, errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return False
    kind = determine_completed_subtype(Path(out_file), lines)
    return kind in PROPERTY_CALC_TYPES or kind == "PROPERTIES"


class CrystalOutToCifConverter:
    """Main converter class for CRYSTAL output to CIF conversion"""

    def __init__(self, options: Optional[Dict[str, Any]] = None):
        """
        Initialize the converter with options.

        Args:
            options: Dictionary of conversion options
        """
        self.parser = None  # Will be initialized per file
        self.options = options or {}
        self.converted_files = []
        self.failed_files = []
        self.skipped_files = []     # properties outputs (no geometry): skipped, not failed
        self.found_none = False     # a folder with no output in it (exit status 2)
        self.verified_files = []      # Files that passed verification
        self.verify_failed_files = [] # Files that failed verification (file, message)
        self._cif_for = {}            # resolved output -> the CIF its plan names (plan_names)
        self._notes_said = set()      # a record's note is said once

    @staticmethod
    def format_element_symbol(symbol: str) -> str:
        """
        Ensure proper capitalization of element symbols.

        Element symbols should be formatted as:
        - Single letter: Uppercase (e.g., 'C', 'N', 'O')
        - Two letters: First uppercase, second lowercase (e.g., 'Bi', 'Si', 'Al')

        This prevents issues where 'BI' (Boron + Iodine) is misinterpreted instead of 'Bi' (Bismuth).

        Args:
            symbol: Element symbol (may be improperly capitalized)

        Returns:
            Properly capitalized element symbol
        """
        if not symbol or not isinstance(symbol, str):
            return symbol

        # Proper capitalization: first letter uppercase, rest lowercase
        return symbol[0].upper() + symbol[1:].lower() if len(symbol) > 1 else symbol.upper()

    @staticmethod
    def format_spacegroup_symbol(symbol: str) -> str:
        """
        Format space group symbol with proper spacing for CIF files.

        Many CIF readers (like VESTA) expect space group symbols in expanded format
        with spaces between components: 'I -4 3 d' not 'I-43d'.

        Args:
            symbol: Compact space group symbol (e.g., 'I-43d', 'Fd-3m', 'P21/c')

        Returns:
            Expanded space group symbol with proper spacing
        """
        if not symbol or not isinstance(symbol, str):
            return symbol

        # Already has spaces - return as-is
        if ' ' in symbol and symbol != "P 1":
            return symbol

        # Handle common cubic space groups with -4 and -3 rotoinversions
        # Pattern: Lattice-43x or Lattice-3x
        import re

        # Handle patterns like I-43d, F-43c, P-43n -> I -4 3 d, F -4 3 c, P -4 3 n
        match = re.match(r'^([PIFABC])(-?)(\d)(\d)([a-z])$', symbol)
        if match:
            lattice, neg, n1, n2, suffix = match.groups()
            if neg:
                return f"{lattice} -{n1} {n2} {suffix}"
            else:
                return f"{lattice} {n1} {n2} {suffix}"

        # Handle patterns like Fd-3m, Ia-3d, Pm-3m -> F d -3 m, I a -3 d, P m -3 m
        match = re.match(r'^([PIFABC])([a-z]?)(-?)(\d)([a-z])$', symbol)
        if match:
            lattice, centering, neg, n, suffix = match.groups()
            if centering:
                if neg:
                    return f"{lattice} {centering} -{n} {suffix}"
                else:
                    return f"{lattice} {centering} {n} {suffix}"
            else:
                if neg:
                    return f"{lattice} -{n} {suffix}"
                else:
                    return f"{lattice} {n} {suffix}"

        # Handle patterns like P21/c, P21/n -> P 21/c, P 21/n
        match = re.match(r'^([PIFABC])(\d+)/([a-z])$', symbol)
        if match:
            lattice, n, suffix = match.groups()
            return f"{lattice} {n}/{suffix}"

        # Handle patterns like P212121 -> P 21 21 21
        match = re.match(r'^([PIFABC])(\d+)(\d+)(\d+)$', symbol)
        if match:
            lattice, n1, n2, n3 = match.groups()
            return f"{lattice} {n1} {n2} {n3}"

        # Handle R-3m, R-3c type -> R -3 m, R -3 c
        match = re.match(r'^([R])(-?)(\d)([a-z])$', symbol)
        if match:
            lattice, neg, n, suffix = match.groups()
            if neg:
                return f"{lattice} -{n} {suffix}"
            else:
                return f"{lattice} {n} {suffix}"

        # Return as-is if no pattern matches
        return symbol

    def detect_calculation_type(self, content: str) -> str:
        """
        Detect the calculation type from output content.

        Args:
            content: CRYSTAL output file content

        Returns:
            str: Calculation type ('OPT', 'SP', 'FREQ', 'UNKNOWN')
        """
        # Judged from lines CRYSTAL prints, never a bare keyword search: the
        # echoed title of an SP named "..._BULK_OPTGEOM_..." holds "OPTGEOM".
        if is_optimization_output(content):
            return "OPT"

        if is_frequency_output(content):
            return "FREQ"

        # Look for single point indicators
        if "SINGLE POINT CALCULATION" in content or "SCF" in content:
            return "SP"

        return "UNKNOWN"

    @staticmethod
    def _parse_origin_shift(content: str) -> Tuple[float, float, float]:
        """
        Parse 'SHIFT OF THE ORIGIN : a/b a/b a/b' from CRYSTAL output.

        CRYSTAL emits this line when the input uses a non-standard origin
        (IFSO=1) for a centrosymmetric space group with two origin choices.
        The three components are the shift CRYSTAL applies to convert
        between origin 1 (user input) and the standard origin 2.
        Each component is either an integer (e.g. "0") or a fraction
        (e.g. "7/8", "1/4"). Returns (0, 0, 0) if the line is absent.
        """
        match = re.search(
            r"SHIFT OF THE ORIGIN\s*:\s*(\S+)\s+(\S+)\s+(\S+)", content
        )
        if not match:
            return (0.0, 0.0, 0.0)

        def _to_float(tok: str) -> float:
            if "/" in tok:
                num, den = tok.split("/", 1)
                return float(num) / float(den)
            return float(tok)

        try:
            return (
                _to_float(match.group(1)),
                _to_float(match.group(2)),
                _to_float(match.group(3)),
            )
        except (ValueError, ZeroDivisionError):
            return (0.0, 0.0, 0.0)

    def extract_best_geometry(self, output_data: Dict[str, Any], calc_type: str) -> Dict[str, Any]:
        """
        Extract the most appropriate geometry based on calculation type.

        Args:
            output_data: Parsed output data from CrystalOutputParser
            calc_type: Calculation type

        Returns:
            Dict containing the best geometry data
        """
        # For now, use the geometry from the parser
        # TODO: Implement priority-based geometry selection
        return output_data

    def validate_geometry(self, geometry_data: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate that the extracted geometry is reasonable.

        Args:
            geometry_data: Geometry data to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check if we have coordinates
        if not geometry_data.get("coordinates"):
            return False, "No atomic coordinates found"

        # Check if we have cell parameters for periodic systems
        dimensionality = geometry_data.get("dimensionality", "CRYSTAL")
        if dimensionality != "MOLECULE" and not geometry_data.get("conventional_cell"):
            return False, f"No cell parameters found for {dimensionality} calculation"

        # Check for reasonable coordinate values
        coords = geometry_data["coordinates"]
        for coord in coords:
            try:
                x, y, z = float(coord["x"]), float(coord["y"]), float(coord["z"])
                if abs(x) > 1000 or abs(y) > 1000 or abs(z) > 1000:
                    return False, f"Unreasonable coordinate values found: {x}, {y}, {z}"
            except (ValueError, KeyError) as e:
                return False, f"Invalid coordinate data: {e}"

        return True, ""

    def format_cell_parameters(
        self,
        cell_params: List[float],
        dimensionality: str,
        np_extents: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """
        Format cell parameters based on dimensionality.

        Args:
            cell_params: List of [a, b, c, alpha, beta, gamma]
            dimensionality: System dimensionality
            np_extents: Cartesian span (max-min, in Angstrom) of the atoms
                along each non-periodic axis, keyed "y"/"z". Used to size
                the non-periodic cell axes so the whole slab/wire fits with
                the requested vacuum gap.

        Returns:
            Dict with formatted cell parameters
        """
        # Convert to float in case they come as strings
        a, b, c, alpha, beta, gamma = [float(x) for x in cell_params[:6]]

        vacuum_thickness = float(self.options.get("vacuum_thickness", 20.0))
        np_extents = np_extents or {}

        if dimensionality == "SLAB":
            # c-axis = slab thickness + vacuum gap, so the separation between
            # periodic slab images equals vacuum_thickness regardless of how
            # thick the slab is. A fixed c (= vacuum) made thick slabs spill
            # past the cell, wrapping atoms back to the bottom.
            c = np_extents.get("z", 0.0) + vacuum_thickness
        elif dimensionality == "POLYMER":
            # For 1D materials, size both non-periodic axes (b, c) the same way
            b = np_extents.get("y", 0.0) + vacuum_thickness
            c = np_extents.get("z", 0.0) + vacuum_thickness
        elif dimensionality == "MOLECULE":
            # For 0D materials, use large cell
            a = max(a, vacuum_thickness)
            b = max(b, vacuum_thickness)
            c = max(c, vacuum_thickness)

        return {
            "a": a, "b": b, "c": c,
            "alpha": alpha, "beta": beta, "gamma": gamma
        }

    def write_cif_file(self, geometry_data: Dict[str, Any], output_path: str, data_name: Optional[str] = None) -> None:
        """
        Write geometry data to CIF format.

        Args:
            geometry_data: Geometry data to write
            output_path: Output CIF file path
            data_name: the name of the data block (default: the file's stem); given, the file is a temporary one
                the caller moves into place
        """
        if data_name is None:
            from . import menu_nav
            menu_nav.note_written(output_path)
        with open(output_path, 'w') as f:
            # CIF header
            base_name = data_name or Path(output_path).stem
            f.write(f"data_{base_name}\n\n")

            # Add metadata if requested
            if self.options.get("include_metadata", False):
                f.write(f"# Generated by MACE CrystalOutToCif.py\n")
                f.write(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Dimensionality: {geometry_data.get('dimensionality', 'UNKNOWN')}\n")
                f.write(f"# Space group: {geometry_data.get('spacegroup', 'Unknown')}\n\n")

            # Cell parameters - choose based on mode
            dimensionality = geometry_data.get("dimensionality", "CRYSTAL")
            preserve_symmetry = self.options.get("preserve_symmetry", False)

            if preserve_symmetry:
                # For symmetry-preserved CIF, use conventional (crystallographic) cell
                cell_params = geometry_data.get("conventional_cell", [])
            else:
                # For default mode, prefer primitive cell for consistency with coordinates
                cell_params = geometry_data.get("primitive_cell", [])
                if not cell_params:
                    cell_params = geometry_data.get("conventional_cell", [])

            # For molecules or if no cell parameters, use defaults based on coordinates
            if not cell_params or len(cell_params) < 6:
                if dimensionality == "MOLECULE":
                    # For molecules, create a box that encompasses the coordinates with vacuum
                    coords = geometry_data["coordinates"]
                    if coords:
                        # Find min/max coordinates to size the box
                        xs = [float(c["x"]) for c in coords]
                        ys = [float(c["y"]) for c in coords]
                        zs = [float(c["z"]) for c in coords]

                        # Box size = max - min + 2 * vacuum_thickness
                        vacuum = float(self.options.get("vacuum_thickness", 20.0))
                        a = max(xs) - min(xs) + 2 * vacuum
                        b = max(ys) - min(ys) + 2 * vacuum
                        c = max(zs) - min(zs) + 2 * vacuum
                        cell_params = [a, b, c, 90.0, 90.0, 90.0]
                    else:
                        # Fallback to default
                        cell_params = [50.0, 50.0, 50.0, 90.0, 90.0, 90.0]
                else:
                    # Default cell for other dimensionalities
                    cell_params = [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]

            # For SLAB/POLYMER, measure the Cartesian span along the non-periodic
            # axes so the cell can be sized to fit the slab/wire plus vacuum, and
            # so coordinates can be offset to sit inside the cell (no wrap-around).
            np_extents = {}
            np_offsets = {}
            vacuum_thickness = float(self.options.get("vacuum_thickness", 20.0))
            if dimensionality in ("SLAB", "POLYMER"):
                np_coords = geometry_data.get("coordinates", [])
                if np_coords:
                    if dimensionality == "SLAB":
                        zs = [float(c["z"]) for c in np_coords]
                        np_extents["z"] = max(zs) - min(zs)
                        np_offsets["z"] = min(zs)
                    else:  # POLYMER: y and z are non-periodic Cartesian
                        ys = [float(c["y"]) for c in np_coords]
                        zs = [float(c["z"]) for c in np_coords]
                        np_extents["y"] = max(ys) - min(ys)
                        np_extents["z"] = max(zs) - min(zs)
                        np_offsets["y"] = min(ys)
                        np_offsets["z"] = min(zs)

            cell = self.format_cell_parameters(cell_params, dimensionality, np_extents)
            precision = int(self.options.get("precision", 6))

            f.write(f"_cell_length_a    {cell['a']:.{precision}f}\n")
            f.write(f"_cell_length_b    {cell['b']:.{precision}f}\n")
            f.write(f"_cell_length_c    {cell['c']:.{precision}f}\n")
            f.write(f"_cell_angle_alpha {cell['alpha']:.{precision}f}\n")
            f.write(f"_cell_angle_beta  {cell['beta']:.{precision}f}\n")
            f.write(f"_cell_angle_gamma {cell['gamma']:.{precision}f}\n\n")

            # Space group handling (preserve_symmetry already set above)
            if preserve_symmetry and geometry_data.get("spacegroup"):
                # Use actual space group from CRYSTAL calculation
                sg_number = geometry_data["spacegroup"]
                # Get Hermann-Mauguin symbol from number if available
                from .d12_constants import SPACEGROUP_SYMBOLS
                sg_symbol = SPACEGROUP_SYMBOLS.get(sg_number, "P 1")
            elif self.options.get("space_group"):
                # User override
                sg_symbol = self.options["space_group"]
                # Try to get number from symbol
                from .d12_constants import SPACEGROUP_SYMBOL_TO_NUMBER
                sg_number = SPACEGROUP_SYMBOL_TO_NUMBER.get(sg_symbol, 1)
            else:
                # Default to P1
                sg_symbol = "P 1"
                sg_number = 1

            # Format space group symbol with proper spacing for CIF
            # e.g., 'I-43d' -> 'I -4 3 d', 'Fd-3m' -> 'F d -3 m'
            sg_symbol_formatted = self.format_spacegroup_symbol(sg_symbol)

            # Use newer CIF format tags for better software compatibility
            f.write(f"_space_group_name_H-M_alt       '{sg_symbol_formatted}'\n")
            f.write(f"_space_group_IT_number          {sg_number}\n\n")

            # Symmetry operations: the identity in the default (P1) mode; with preserve_symmetry the space group's
            # operators in the setting the coordinates below are in (ITA origin choice 2, hexagonal axes for an R
            # group: mace.utils.setting.deck_hall), as mace/preopt/cifout.py writes them, so a reader rebuilds the
            # same atoms without guessing them from the symbol (F456-73)
            if not preserve_symmetry:
                f.write("loop_\n")
                f.write("_space_group_symop_operation_xyz\n")
                f.write("   'x, y, z'\n\n")
            elif dimensionality == "CRYSTAL" and 1 <= int(sg_number) <= 230:
                from mace.preopt.cifout import _xyz
                from mace.utils.setting import deck_hall, operators
                f.write("loop_\n")
                f.write("_space_group_symop_operation_xyz\n")
                for rot, trans in operators(deck_hall(int(sg_number))):
                    f.write(f"   '{_xyz(rot, trans)}'\n")
                f.write("\n")

            # Atomic coordinates
            f.write("loop_\n")
            f.write("_atom_site_label\n")
            f.write("_atom_site_type_symbol\n")
            f.write("_atom_site_fract_x\n")
            f.write("_atom_site_fract_y\n")
            f.write("_atom_site_fract_z\n")

            # Select appropriate coordinates based on mode
            origin_shift = geometry_data.get("origin_shift", (0.0, 0.0, 0.0))
            coords_in_conventional_basis = False
            if preserve_symmetry:
                # For symmetry-preserved CIF, use crystallographic coordinates if available
                # These are in the conventional cell basis, matching the space group
                crystallographic_coords = geometry_data.get("crystallographic_coordinates", [])
                if crystallographic_coords:
                    coordinates = crystallographic_coords
                    coords_in_conventional_basis = True
                    if self.options.get("verbose", False):
                        print(f"  Using crystallographic coordinates ({len(crystallographic_coords)} atoms)")
                else:
                    # Fallback to primitive coordinates if crystallographic not available
                    coordinates = geometry_data["coordinates"]
                    if self.options.get("verbose", False):
                        print(f"  Warning: Crystallographic coordinates not found, using primitive")
                    # For primitive Bravais lattices (P), CRYSTAL omits the
                    # CRYSTALLOGRAPHIC CELL section because primitive == conventional.
                    # In that case the primitive coords are already in the
                    # conventional basis, so the origin shift can still be applied.
                    try:
                        prim = [float(p) for p in geometry_data.get("primitive_cell", [])[:6]]
                        conv = [float(p) for p in geometry_data.get("conventional_cell", [])[:6]]
                        if len(prim) == 6 and len(conv) == 6 and all(
                            abs(a - b) < 1e-4 for a, b in zip(prim, conv)
                        ):
                            coords_in_conventional_basis = True
                    except (ValueError, TypeError):
                        pass
                # Filter to unique atoms only
                coordinates = [c for c in coordinates if c.get("is_unique", True)]
            else:
                # Default mode: use primitive coordinates (all atoms)
                coordinates = geometry_data["coordinates"]

            # Convert origin-1 coords to standard origin-2 by subtracting the
            # SHIFT OF THE ORIGIN that CRYSTAL itself reported. Only valid when
            # coords are in the conventional cell basis (preserve_symmetry mode).
            apply_shift = (
                dimensionality == "CRYSTAL"
                and coords_in_conventional_basis
                and any(abs(s) > 1e-6 for s in origin_shift)
            )
            if apply_shift and self.options.get("verbose", False):
                print(
                    f"  Applying origin shift {origin_shift} from CRYSTAL output "
                    f"(IFSO=1 -> standard origin-2 coords)"
                )
            elif (
                not coords_in_conventional_basis
                and any(abs(s) > 1e-6 for s in origin_shift)
                and self.options.get("verbose", False)
            ):
                print(
                    f"  Note: CRYSTAL reported origin shift {origin_shift} but coords "
                    f"are not in conventional basis; not applying. Use --preserve-symmetry "
                    f"for standard origin-2 CIF."
                )

            atom_counts = {}

            for coord in coordinates:
                atom_num = int(coord["atom_number"])

                # Handle ECP basis sets: CRYSTAL adds +200 to atomic numbers for ECP atoms
                # e.g., Pt (Z=78) becomes 278 with ECP basis sets
                actual_atom_num = atom_num - 200 if atom_num > 200 else atom_num
                raw_symbol = ATOMIC_NUMBER_TO_SYMBOL.get(actual_atom_num, f"X{atom_num}")

                # Ensure proper capitalization: 'Bi' not 'BI', 'Si' not 'SI', etc.
                symbol = self.format_element_symbol(raw_symbol)

                # Create unique labels
                if symbol not in atom_counts:
                    atom_counts[symbol] = 0
                atom_counts[symbol] += 1
                label = f"{symbol}{atom_counts[symbol]}"

                # Handle coordinates based on dimensionality
                if dimensionality == "SLAB":
                    # For SLAB: x,y fractional, z Cartesian (convert to fractional).
                    # Offset z by (z_min - vacuum/2) so the slab is centered in the
                    # cell with vacuum_thickness of vacuum split above and below;
                    # this keeps every atom inside [0,1) regardless of slab thickness.
                    x_fract = float(coord["x"])
                    y_fract = float(coord["y"])
                    z_cart = float(coord["z"])
                    z_origin = np_offsets.get("z", 0.0) - vacuum_thickness / 2.0
                    z_fract = (z_cart - z_origin) / cell["c"]
                elif dimensionality == "POLYMER":
                    # For POLYMER: x fractional, y,z Cartesian (centered with vacuum)
                    x_fract = float(coord["x"])
                    y_cart = float(coord["y"])
                    z_cart = float(coord["z"])
                    y_origin = np_offsets.get("y", 0.0) - vacuum_thickness / 2.0
                    z_origin = np_offsets.get("z", 0.0) - vacuum_thickness / 2.0
                    y_fract = (y_cart - y_origin) / cell["b"]
                    z_fract = (z_cart - z_origin) / cell["c"]
                elif dimensionality == "MOLECULE":
                    # For MOLECULE: all Cartesian (convert to fractional)
                    # Coordinates need to be shifted to be relative to box origin
                    x_cart = float(coord["x"])
                    y_cart = float(coord["y"])
                    z_cart = float(coord["z"])

                    # Find min coordinates to shift the molecule to start near origin
                    coords = geometry_data["coordinates"]
                    x_min = min(float(c["x"]) for c in coords)
                    y_min = min(float(c["y"]) for c in coords)
                    z_min = min(float(c["z"]) for c in coords)

                    # Shift coordinates to be relative to box origin with vacuum padding
                    vacuum = float(self.options.get("vacuum_thickness", 20.0))
                    x_shifted = x_cart - x_min + vacuum
                    y_shifted = y_cart - y_min + vacuum
                    z_shifted = z_cart - z_min + vacuum

                    # Convert to fractional
                    x_fract = x_shifted / cell["a"]
                    y_fract = y_shifted / cell["b"]
                    z_fract = z_shifted / cell["c"]
                else:
                    # For CRYSTAL: all fractional
                    x_fract = float(coord["x"])
                    y_fract = float(coord["y"])
                    z_fract = float(coord["z"])

                if apply_shift:
                    x_fract = (x_fract - origin_shift[0]) % 1.0
                    y_fract = (y_fract - origin_shift[1]) % 1.0
                    z_fract = (z_fract - origin_shift[2]) % 1.0

                f.write(f"{label:8s} {symbol:2s} {x_fract:12.{precision}f} {y_fract:12.{precision}f} {z_fract:12.{precision}f}\n")

    def verify_symmetry(self, geometry_data: Dict[str, Any], tolerance: float = 0.01) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Verify that symmetrized CIF matches P1 representation.

        Compares the full P1 atom list against the symmetry-expanded unique atoms
        to ensure the space group and origin are correctly applied.

        Args:
            geometry_data: Geometry data from parser
            tolerance: Position tolerance in fractional coordinates (default: 0.01)

        Returns:
            Tuple of (is_valid, message, details_dict)
        """
        if not NUMPY_AVAILABLE or not SPGLIB_AVAILABLE:
            return False, "Verification requires numpy and spglib packages", {}

        details = {
            "p1_atom_count": 0,
            "unique_atom_count": 0,
            "expanded_atom_count": 0,
            "space_group_detected": None,
            "space_group_input": None,
            "position_matches": 0,
            "position_mismatches": 0,
        }

        from mace.utils.spg import check_cell
        try:
            # Get all coordinates (P1 representation)
            all_coords = geometry_data.get("coordinates", [])
            if not all_coords:
                return False, "No coordinates found in geometry data", details

            details["p1_atom_count"] = len(all_coords)

            # Get cell parameters
            cell_params = geometry_data.get("primitive_cell", [])
            if not cell_params:
                cell_params = geometry_data.get("conventional_cell", [])
            if not cell_params or len(cell_params) < 6:
                return False, "No cell parameters found", details

            a, b, c = float(cell_params[0]), float(cell_params[1]), float(cell_params[2])
            alpha, beta, gamma = float(cell_params[3]), float(cell_params[4]), float(cell_params[5])

            # Convert angles to radians
            alpha_rad = np.radians(alpha)
            beta_rad = np.radians(beta)
            gamma_rad = np.radians(gamma)

            # Build lattice vectors
            cos_alpha = np.cos(alpha_rad)
            cos_beta = np.cos(beta_rad)
            cos_gamma = np.cos(gamma_rad)
            sin_gamma = np.sin(gamma_rad)

            # Standard crystallographic convention for lattice vectors
            lattice = np.array([
                [a, 0, 0],
                [b * cos_gamma, b * sin_gamma, 0],
                [c * cos_beta,
                 c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma,
                 c * np.sqrt(1 - cos_alpha**2 - cos_beta**2 - cos_gamma**2 +
                            2 * cos_alpha * cos_beta * cos_gamma) / sin_gamma]
            ])

            # Build positions and atomic numbers arrays
            positions = []
            numbers = []
            for coord in all_coords:
                x = float(coord["x"])
                y = float(coord["y"])
                z = float(coord["z"])
                positions.append([x, y, z])

                atom_num = int(coord["atom_number"])
                # Handle ECP atoms (CRYSTAL adds +200)
                if atom_num > 200:
                    atom_num -= 200
                numbers.append(atom_num)

            positions = np.array(positions)
            numbers = np.array(numbers)

            # Use spglib to find symmetry from P1 coordinates
            cell = (lattice, positions, numbers)

            check_cell(lattice, positions)
            # Get space group
            sg_info = spglib.get_spacegroup(cell, symprec=tolerance)
            if sg_info:
                details["space_group_detected"] = sg_info

            # Get symmetry dataset
            dataset = spglib.get_symmetry_dataset(cell, symprec=tolerance)
            if dataset is None:
                return False, "spglib could not determine symmetry", details

            # Use attribute access (spglib >= 2.0) with fallback for older versions
            try:
                sg_number = dataset.number
                equivalent_atoms = dataset.equivalent_atoms
                rotations = dataset.rotations
                translations = dataset.translations
            except AttributeError:
                # Fallback for older spglib versions
                sg_number = dataset['number']
                equivalent_atoms = dataset['equivalent_atoms']
                rotations = dataset['rotations']
                translations = dataset['translations']

            details["space_group_input"] = geometry_data.get("spacegroup", "Unknown")

            # Find unique atoms (equivalent atoms mapping)
            unique_indices = np.unique(equivalent_atoms, return_index=True)[1]
            details["unique_atom_count"] = len(unique_indices)

            # Get symmetry operations
            n_ops = len(rotations)

            # Expand unique atoms using symmetry operations
            expanded_positions = []
            expanded_numbers = []

            for idx in unique_indices:
                pos = positions[idx]
                num = numbers[idx]

                for i in range(n_ops):
                    # Apply symmetry operation: R * pos + t
                    new_pos = np.dot(rotations[i], pos) + translations[i]
                    # Wrap to [0, 1)
                    new_pos = new_pos % 1.0

                    # Check if this position already exists
                    is_duplicate = False
                    for existing_pos in expanded_positions:
                        diff = np.abs(new_pos - existing_pos)
                        # Handle periodic boundary
                        diff = np.minimum(diff, 1 - diff)
                        if np.all(diff < tolerance):
                            is_duplicate = True
                            break

                    if not is_duplicate:
                        expanded_positions.append(new_pos)
                        expanded_numbers.append(num)

            expanded_positions = np.array(expanded_positions)
            expanded_numbers = np.array(expanded_numbers)
            details["expanded_atom_count"] = len(expanded_positions)

            # Compare P1 vs expanded
            if len(all_coords) != len(expanded_positions):
                msg = (f"Atom count mismatch: P1 has {len(all_coords)} atoms, "
                       f"symmetry expansion gives {len(expanded_positions)} atoms")
                return False, msg, details

            # Match each P1 atom to an expanded atom
            matched = [False] * len(expanded_positions)
            for i, coord in enumerate(all_coords):
                p1_pos = np.array([float(coord["x"]), float(coord["y"]), float(coord["z"])])
                p1_pos = p1_pos % 1.0  # Wrap to [0, 1)

                atom_num = int(coord["atom_number"])
                if atom_num > 200:
                    atom_num -= 200

                found_match = False
                for j, (exp_pos, exp_num) in enumerate(zip(expanded_positions, expanded_numbers)):
                    if matched[j]:
                        continue
                    if exp_num != atom_num:
                        continue

                    diff = np.abs(p1_pos - exp_pos)
                    diff = np.minimum(diff, 1 - diff)  # Periodic boundary

                    if np.all(diff < tolerance):
                        matched[j] = True
                        found_match = True
                        details["position_matches"] += 1
                        break

                if not found_match:
                    details["position_mismatches"] += 1

            if details["position_mismatches"] > 0:
                msg = (f"Position mismatch: {details['position_mismatches']} atoms in P1 "
                       f"could not be matched to symmetry-expanded positions")
                return False, msg, details

            # Success
            msg = (f"Verification passed: {details['p1_atom_count']} P1 atoms match "
                   f"{details['unique_atom_count']} unique atoms expanded to "
                   f"{details['expanded_atom_count']} (SG: {sg_info})")
            return True, msg, details

        except Exception as e:
            return False, f"Verification error: {str(e)}", details

    def read_back_problem(self, content: str, cif_file: str) -> Optional[str]:
        """Why a --preserve-symmetry CIF of a 3D output does not read back to the output's atoms, or None (F456-202).

        The CIF is read by MACE's reader (``mace.utils.cif_symbols.read_cif``, which expands its operator loop) and
        compared with the output's own last "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS" and "CARTESIAN
        COORDINATES - PRIMITIVE CELL" blocks: the same atoms of each element per volume, and every atom's
        distances to its neighbors within READ_BACK_CUTOFF those of an atom of the same element (READ_BACK_TOL; a
        neighbor within the tolerance of the cutoff may be on one side only). None when the
        output has no such blocks or ASE is missing (nothing to compare)."""
        from mace.utils.cif_symbols import read_cif      # imports ASE only when it reads
        try:
            import numpy as np
            from ase import Atoms
            from ase.neighborlist import neighbor_list
        except ImportError:
            return None
        lines = content.splitlines()
        vec = [i for i, x in enumerate(lines) if "DIRECT LATTICE VECTORS CARTESIAN COMPONENTS" in x]
        cart = [i for i, x in enumerate(lines) if "CARTESIAN COORDINATES - PRIMITIVE CELL" in x]
        if not vec or not cart:
            return None
        def number(text):
            # Fortran drops the E of a three-digit exponent: -1.213352918592-100
            return float(re.sub(r"(?<=\d)([+-]\d{3})$", r"E\1", text))

        try:
            cell = [[number(v) for v in x.split()[:3]] for x in lines[vec[-1] + 2:vec[-1] + 5]]
            zs, pos = [], []
            for x in lines[cart[-1] + 1:]:
                w = x.split()
                if len(w) >= 6 and w[0].isdigit():
                    zs.append(int(w[1]) % 100)
                    pos.append([number(v) for v in w[3:6]])
                elif zs:
                    break
            ref = Atoms(numbers=zs, positions=pos, cell=cell, pbc=True)
        except (ValueError, IndexError):
            return None                         # the output's own blocks cannot be read: nothing to compare
        try:
            got = read_cif(cif_file)
            got.pbc = True
        except Exception as exc:  # boundary: a file MACE's reader cannot read back is refused, not a crash
            return f"MACE's reader cannot read it back: {exc}"

        def per_volume(a):
            vol = abs(a.get_volume())
            return {int(z): int(n) / vol for z, n in zip(*np.unique(a.numbers, return_counts=True))}

        def nearest(a, cutoff):
            i, d = neighbor_list("id", a, cutoff)
            return [np.sort(d[i == k]) for k in range(len(a))]

        def same(f, r):
            """f (within the cutoff) is r (within the cutoff and the tolerance) but for neighbors at the cutoff."""
            return len(r) >= len(f) and float(np.max(np.abs(r[:len(f)] - f), initial=0.0)) <= READ_BACK_TOL and \
                all(x >= READ_BACK_CUTOFF - READ_BACK_TOL for x in r[len(f):])

        mine, theirs = per_volume(got), per_volume(ref)
        if set(mine) != set(theirs) or any(abs(mine[z] - theirs[z]) > 1e-4 * theirs[z] for z in theirs):
            return f"{len(got)} atoms in a cell of {abs(got.get_volume()):.3f} A^3 for the output's {len(ref)} in " \
                   f"{abs(ref.get_volume()):.3f} A^3"
        own = {}
        for z, f in zip(ref.numbers, nearest(ref, READ_BACK_CUTOFF + READ_BACK_TOL)):
            own.setdefault(int(z), []).append(f)
        for z, f in zip(got.numbers, nearest(got, READ_BACK_CUTOFF)):
            if not any(same(f, r) for r in own.get(int(z), [])):
                return "an atom's neighbors are not those of any atom of the output"
        return None

    def convert_file(self, out_file: str, cif_file: Optional[str] = None) -> bool:
        """
        Convert a single CRYSTAL output file to CIF.

        Args:
            out_file: Path to CRYSTAL output file
            cif_file: Output CIF file path (auto-generated if None)

        Returns:
            bool: True if conversion successful
        """
        try:
            if not os.path.exists(out_file):
                print(f"Error: Input file {out_file} not found")
                return False

            if self.options.get("verbose", False):
                print(f"Processing: {out_file}")

            # Parse the output file
            self.parser = CrystalOutputParser(out_file)
            output_data = self.parser.parse()

            # Detect calculation type
            with open(out_file, 'r') as f:
                content = f.read()
            calc_type = self.detect_calculation_type(content)

            # Extract CRYSTAL's reported origin shift (non-zero only when IFSO=1
            # was used for a centrosymmetric SG with two origin choices).
            output_data["origin_shift"] = self._parse_origin_shift(content)

            if self.options.get("verbose", False):
                print(f"  Detected calculation type: {calc_type}")
                print(f"  Dimensionality: {output_data.get('dimensionality', 'UNKNOWN')}")

            # Extract best geometry
            geometry_data = self.extract_best_geometry(output_data, calc_type)

            # Validate geometry
            is_valid, error_msg = self.validate_geometry(geometry_data)
            if not is_valid:
                print(f"Error: Invalid geometry in {out_file}: {error_msg}")
                self.failed_files.append((out_file, error_msg))
                return False

            # Generate output filename if not provided: the run name its plan gave it, else its own stem
            if cif_file is None:
                cif_file = self._cif_for.get(str(Path(out_file).resolve()))
            if cif_file is None:
                base_name = Path(out_file).stem
                output_dir = self.options.get("output_dir")
                if output_dir is None:
                    output_dir = Path(out_file).parent
                cif_file = os.path.join(str(output_dir), f"{base_name}.cif")

            # Create output directory if needed
            if cif_file:
                os.makedirs(os.path.dirname(cif_file), exist_ok=True)

            # Check for dry run
            if self.options.get("dry_run", False):
                print(f"  Would create: {cif_file}")
                return True

            # Write the CIF into a temporary file first: it becomes cif_file only when it reads back and MACE may
            # replace what is there (_kept), so a refused read-back removes only the file this run wrote
            fd, tmp = tempfile.mkstemp(suffix=".cif")
            os.close(fd)
            try:
                self.write_cif_file(geometry_data, tmp, data_name=Path(cif_file).stem)
                if self.options.get("preserve_symmetry") and geometry_data.get("dimensionality", "CRYSTAL") == "CRYSTAL":
                    # the space group's operators rebuild the output's atoms, or the file is not kept (F456-202)
                    why = self.read_back_problem(content, tmp)
                    if why:
                        msg = READ_BACK_REFUSED.format(number=geometry_data.get("spacegroup", "?"), why=why)
                        print(f"Error: {out_file}: {msg}")
                        self.failed_files.append((out_file, msg))
                        return False
                with open(tmp, "rb") as fh:
                    data = fh.read()
                kept = self._kept(out_file, cif_file, data)
                if kept:
                    print(f"{out_file}: {kept}")
                    self.failed_files.append((out_file, kept))
                    return False
                from . import menu_nav
                menu_nav.note_written(cif_file)
                with open(cif_file, "wb") as fh:
                    fh.write(data)
            finally:
                os.remove(tmp)

            if self.options.get("verbose", False):
                print(f"  Created: {cif_file}")
            self._record(cif_file, out_file)

            # Run symmetry verification if requested
            if self.options.get("verify", False):
                # Only verify 3D crystals (not slabs, polymers, molecules)
                if geometry_data.get("dimensionality", "CRYSTAL") == "CRYSTAL":
                    tolerance = self.options.get("verify_tolerance", 0.01)
                    is_valid, msg, details = self.verify_symmetry(geometry_data, tolerance)

                    if is_valid:
                        if self.options.get("verbose", False):
                            print(f"  [VERIFY OK] {msg}")
                        self.verified_files.append((out_file, msg))
                    else:
                        print(f"  [VERIFY FAIL] {msg}")
                        self.verify_failed_files.append((out_file, msg, details))
                        if self.options.get("verbose", False) and details:
                            print(f"    Details: P1={details.get('p1_atom_count', '?')} atoms, "
                                  f"Unique={details.get('unique_atom_count', '?')}, "
                                  f"Expanded={details.get('expanded_atom_count', '?')}")
                            if details.get("space_group_detected"):
                                print(f"    Detected SG: {details['space_group_detected']}")
                else:
                    if self.options.get("verbose", False):
                        print(f"  [VERIFY SKIP] Symmetry verification only for 3D crystals")

            self.converted_files.append((out_file, cif_file))
            return True

        except Exception as e:
            if _is_properties_run(out_file):
                # BAND, DOSS, a map, ...: the properties program prints no geometry (U-351)
                print(f"{out_file}: {SKIPPED}")
                self.skipped_files.append(out_file)
                return False
            error_msg = f"Unexpected error: {str(e)}"
            print(f"Error processing {out_file}: {error_msg}")
            self.failed_files.append((out_file, error_msg))
            return False

    def find_crystal_outputs(self, directory: str) -> List[str]:
        """
        Find all CRYSTAL output files in a directory.

        Args:
            directory: Directory to search

        Returns:
            List of output file paths
        """
        out_files = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.endswith('.out') and not file.startswith('slurm-'):
                    out_files.append(os.path.join(root, file))
        return sorted(out_files)

    def convert_directory(self, directory: str) -> None:
        """
        Batch convert all CRYSTAL output files in a directory.

        Args:
            directory: Directory containing output files
        """
        if not os.path.isdir(directory):
            print(f"Error: {directory} is not a directory")
            return

        out_files = self.find_crystal_outputs(directory)

        if not out_files:
            print(f"No CRYSTAL output files found in {directory}")
            self.found_none = True
            return

        print(f"Found {len(out_files)} output file(s) to convert")

        if self.options.get("dry_run", False):
            print("DRY RUN - no files will be created\n")

        success_count = 0
        for i, out_file in enumerate(out_files, 1):
            print(f"[{i}/{len(out_files)}] ", end="")
            if self.convert_file(out_file):
                success_count += 1
                if not self.options.get("dry_run", False) and not self.options.get("verbose", False):
                    # the counter's line ends with what was written (one line per file)
                    print(f"{out_file} -> {self.converted_files[-1][1]}")

        # Summary
        failed = len(self.failed_files)
        print(f"\nConverted {success_count}, skipped {len(self.skipped_files)}"
              + (f", failed {failed}" if failed else ""))

        # Verification summary (if verification was enabled)
        if self.options.get("verify", False):
            total_verified = len(self.verified_files) + len(self.verify_failed_files)
            print(f"\nVerification results:")
            print(f"  Passed: {len(self.verified_files)}/{total_verified}")
            print(f"  Failed: {len(self.verify_failed_files)}/{total_verified}")

            # Always show verification failures (they're important!)
            if self.verify_failed_files:
                print(f"\n{'='*60}")
                print(f"VERIFICATION FAILURES ({len(self.verify_failed_files)} files):")
                print(f"{'='*60}")
                for out_file, msg, details in self.verify_failed_files:
                    print(f"\n  {Path(out_file).name}:")
                    print(f"    {msg}")
                    if details:
                        print(f"    P1 atoms: {details.get('p1_atom_count', '?')}, "
                              f"Unique: {details.get('unique_atom_count', '?')}, "
                              f"Expanded: {details.get('expanded_atom_count', '?')}")
                        if details.get("space_group_detected"):
                            print(f"    Detected SG: {details['space_group_detected']}")
                        if details.get("space_group_input"):
                            print(f"    Input SG: {details['space_group_input']}")
                print(f"{'='*60}")

        if self.failed_files and self.options.get("verbose", False):
            print("\nFailed conversions:")
            for out_file, error in self.failed_files:
                print(f"  {out_file}: {error}")

    def run(self, targets: List[str]) -> None:
        """
        Run the converter on the given targets.

        Args:
            targets: List of files or directories to convert
        """
        if not targets:
            targets = ["."]  # Default to current directory

        outs = []
        for target in targets:
            if os.path.isfile(target):
                outs.append(target)
            elif os.path.isdir(target):
                outs += self.find_crystal_outputs(target)
        self.plan_names(outs)

        for target in targets:
            if os.path.isfile(target):
                self.convert_file(target)
            elif os.path.isdir(target):
                self.convert_directory(target)
            else:
                print(f"Error: {target} not found")

    def plan_names(self, outs: List[str]) -> None:
        """Settle every output's CIF name before anything is written (``folder_names`` per folder written into:
        --output-dir, else each output's own folder): two outputs of one name are named apart, and the table of names
        is printed when that happened. A name given with --name that cannot be used ends the command (exit 2)."""
        from mace.core import names
        seen, groups = set(), {}
        for out in outs:
            real = str(Path(out).resolve())
            if real in seen:
                continue
            seen.add(real)
            shown = self.options.get("output_dir")
            if shown is None:
                shown = str(Path(out).parent)          # as convert_file names it
            groups.setdefault(str(Path(shown).resolve()), (str(shown), []))[1].append(out)
        try:
            given = names.parse_names(self.options.get("names") or [], [o for _, g in groups.values() for o in g])
            plans = []
            for folder, (shown, group) in sorted(groups.items()):
                mine = {r: n for r, n in given.items() if r in {str(Path(o).resolve()) for o in group}}
                plans.append((shown, folder_names(folder, shown, group, names.stem, lambda run: run + ".cif",
                                                  explicit=mine)))
        except ValueError as exc:
            print(f"mace opt2cif: {exc}", file=sys.stderr)
            sys.exit(2)
        for shown, (plan, notes) in plans:
            if plan.acted:
                for line in names.table(plan):
                    print(line)
            for line in notes:
                print(line)
                self._notes_said.add(line)
            for row in plan.rows:
                self._cif_for[str(Path(row.path).resolve())] = os.path.join(shown, row.run_name + ".cif")
        if any(plan.acted for _, (plan, _) in plans):
            print()

    def _kept(self, out_file: str, cif_file: str, data: bytes) -> Optional[str]:
        """T-N12 when ``cif_file`` lies beside its output, exists, and MACE may not replace it: not --overwrite, not a
        folder MACE stages for itself, the folder's record does not name this output as its writer, and its bytes
        are not ``data`` (a CIF an earlier mace opt2cif wrote from this output is taken over). None otherwise; with
        --output-dir the run-name rule (plan_names) decided."""
        if str(Path(out_file).resolve()) not in self._cif_for or self.options.get("overwrite"):
            return None
        if not os.path.isfile(cif_file):
            return None
        folder = os.path.dirname(cif_file)
        if Path(folder).resolve() != Path(out_file).resolve().parent:
            return None
        from mace.core import names
        if names.is_stage(folder) or names.record.owner(folder, os.path.basename(cif_file), out_file):
            return None
        try:
            with open(cif_file, "rb") as fh:
                if fh.read() == data:
                    return None
        except OSError:
            pass
        return KEPT.format(path=os.path.normpath(cif_file))

    def _record(self, cif_file: str, out_file: str) -> None:
        """Keep the record of the folder ``cif_file`` was written to (``mace.core.names.record``; nothing in a
        stage); a record that cannot be kept is one note, said once."""
        if str(Path(out_file).resolve()) not in self._cif_for:
            return
        from mace.core import names
        note = names.record.write(os.path.dirname(cif_file), {os.path.basename(cif_file): out_file})
        if note and note not in self._notes_said:
            self._notes_said.add(note)
            print(note)

    def exit_status(self) -> int:
        """1 when an output that should convert failed, 2 when no output was found, else 0 (a properties output
        is skipped and counts for neither)."""
        if self.failed_files:
            return 1
        if self.found_none and not self.converted_files and not self.skipped_files:
            return 2
        return 0


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Convert CRYSTAL17/23 output files to CIF format.\n\n"
                    "Supports 3D, 2D, 1D and 0D structures and OPT, SP and FREQ outputs.\n"
                    "Targets are files or directories (e.g. . for the current directory).",
        formatter_class=helpfmt.MaceHelpFormatter,
        epilog="""
Examples:
  %(prog)s material.out
      # Convert single file
  %(prog)s .
      # Convert all files in current directory
  %(prog)s /path/to/calculations/
      # Convert files in specific directory
  %(prog)s . --output-dir cifs/
      # Save CIFs to specific directory
  %(prog)s . --include-metadata --verbose
      # Include metadata and verbose output
  %(prog)s . --dry-run
      # Show what would be converted
  %(prog)s . --preserve-symmetry --verify
      # Symmetrized CIF with verification
  %(prog)s . --verify --verify-tolerance 0.001
      # Strict tolerance check"""
    )

    parser.add_argument(
        "targets",
        nargs="*",
        metavar="TARGET",
        help="CRYSTAL output files or directories to convert"
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        help="Output directory for CIF files (default: same as input)"
    )
    parser.add_argument(
        "--force-dimension",
        choices=["3d", "2d", "1d", "0d"],
        help="Override detected dimensionality"
    )
    parser.add_argument(
        "--space-group",
        default=None,
        metavar="SYMBOL",
        help="Override space group for CIF (default: use from CRYSTAL output or P 1)"
    )
    parser.add_argument(
        "--preserve-symmetry",
        action="store_true",
        help="Preserve crystallographic symmetry (write only unique atoms with actual space group)"
    )
    parser.add_argument(
        "--vacuum-thickness",
        type=float,
        default=20.0,
        metavar="LENGTH",
        help="Vacuum gap between periodic images for 2D/1D materials, added "
             "beyond the slab/wire thickness (default: 20.0 Å). For 0D "
             "molecules, the minimum box dimension."
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=6,
        metavar="N",
        help="Coordinate precision (default: 6)"
    )
    parser.add_argument(
        "--include-metadata",
        action="store_true",
        help="Include calculation metadata in CIF comments"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be converted without creating files"
    )
    parser.add_argument(
        "--name", action="append", default=[], metavar="FILE=NAME",
        help="Write the CIF of the output FILE as NAME.cif (repeat for more outputs; default: none)"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace a CIF beside its output that MACE has no record of writing"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify symmetrized CIF matches P1 representation using spglib (requires numpy, spglib)"
    )
    parser.add_argument(
        "--verify-tolerance",
        type=float,
        default=0.01,
        metavar="X",
        help="Position tolerance for symmetry verification in fractional coords (default: 0.01)"
    )

    args = parser.parse_args()
    from . import menu_nav
    menu_nav.set_command("mace opt2cif")

    # Convert arguments to options dictionary
    options = {
        "output_dir": args.output_dir,
        "force_dimension": args.force_dimension,
        "space_group": args.space_group,
        "preserve_symmetry": args.preserve_symmetry,
        "vacuum_thickness": args.vacuum_thickness,
        "precision": args.precision,
        "include_metadata": args.include_metadata,
        "dry_run": args.dry_run,
        "names": args.name,
        "overwrite": args.overwrite,
        "verbose": args.verbose,
        "verify": args.verify,
        "verify_tolerance": args.verify_tolerance,
    }

    # Check dependencies for verification
    if args.verify and (not NUMPY_AVAILABLE or not SPGLIB_AVAILABLE):
        missing = []
        if not NUMPY_AVAILABLE:
            missing.append("numpy")
        if not SPGLIB_AVAILABLE:
            missing.append("spglib")
        print(f"Warning: --verify requires {', '.join(missing)}. Install with: pip install {' '.join(missing)}")
        print("Continuing without verification...")

    # Create converter and run
    converter = CrystalOutToCifConverter(options)
    converter.run(args.targets)
    sys.exit(converter.exit_status())


if __name__ == "__main__":
    main()