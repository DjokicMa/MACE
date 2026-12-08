"""
CrystalOutputParser: parses CRYSTAL17/23 output files (.out).
Moved here unchanged from d12_parsers.py, which re-exports it.
"""

import re
from typing import Dict, List, Any
from .d12_constants import SPACEGROUP_SYMBOL_TO_NUMBER, SPACEGROUP_ALTERNATIVES
from .soc_ecp import is_two_component_output, mechanics_output_type, mechanics_reference_problem
from .d12_deck_text import DIM_WORDS, LOW_DIM_GROUPS, _dimensionality, _numbers


class CrystalOutputParser:
    """Enhanced parser for CRYSTAL17/23 output files"""

    def __init__(self, output_file: str):
        self.output_file = output_file
        self.data = {
            "primitive_cell": [],
            "conventional_cell": [],
            "coordinates": [],
            "spacegroup": None,
            "dimensionality": None,
            "calculation_type": None,
            "functional": None,
            "basis_set": None,
            "basis_set_type": "INTERNAL",
            "tolerances": {},
            "scf_settings": {},
            "spin_polarized": False,
            "dft_grid": None,
            "dispersion": False,
            "k_points": None,
            "origin_setting": "0 0 0",
            "is_3c_method": False,
            "smearing": False,
            "smearing_width": None,
            "symmetry_operations": [],  # List of symmetry operations in xyz notation
            "lattice_centering": None,  # Lattice centering type (P, I, F, A, B, C, R)
        }

    def parse(self) -> Dict[str, Any]:
        """Parse the output file and extract all relevant data"""
        with open(self.output_file, "r") as f:
            content = f.read()
            lines = content.split("\n")

        # Store the full content for optimization section extraction
        self.data["optimization_content"] = content

        # Extract dimensionality first
        self._extract_dimensionality(lines)

        # The layer/rod group the run used (SLAB/POLYMER only)
        self._extract_low_dim_group(lines)

        # Extract optimized geometry
        self._extract_geometry(content)

        # Extract calculation settings
        self._extract_settings(lines)

        # A two-component run (its .out headers). Whether it had SOC is in its
        # deck, not here; the key is set only for such a run.
        if is_two_component_output(content):
            self.data["two_component"] = True

        return self.data

    def _extract_dimensionality(self, lines: List[str]) -> None:
        """Extract system dimensionality"""
        # First pass - the one CRYSTAL reader (mace/codes/crystal/dimensionality.py):
        # the DIMENSIONALITY line CRYSTAL prints for the system it computed (after
        # SLABCUT, CLUSTER, NANOTUBE...), a properties run's 500 A cell, the banner
        value, _ = _dimensionality.from_text("\n".join(lines))
        if value is not None:
            self.data["dimensionality"] = DIM_WORDS[value]
            return

        # Second pass - check for other indicators
        for i, line in enumerate(lines):
            # Check for CRYSTAL - SCF lines
            if "CRYSTAL - SCF" in line:
                # Default to CRYSTAL if not already set
                if self.data["dimensionality"] is None:
                    self.data["dimensionality"] = "CRYSTAL"
                    
            # Also check input echo section
            if "*                               CRYSTAL" in line:
                # Look for the dimensionality in the next few lines
                for j in range(i, min(i + 10, len(lines))):
                    if "CRYSTAL - PROPERTIES OF THE CRYSTALLINE STATE" in lines[j]:
                        if self.data["dimensionality"] is None:
                            self.data["dimensionality"] = "CRYSTAL"
                        break
                    elif "SLAB" in lines[j] and "CALCULATION" not in lines[j]:
                        if self.data["dimensionality"] is None:
                            self.data["dimensionality"] = "SLAB"
                        break
                    elif "POLYMER" in lines[j]:
                        if self.data["dimensionality"] is None:
                            self.data["dimensionality"] = "POLYMER"
                        break
                    elif "MOLECULE" in lines[j]:
                        if self.data["dimensionality"] is None:
                            self.data["dimensionality"] = "MOLECULE"
                        break
                        
        # Default to CRYSTAL if nothing found
        if self.data["dimensionality"] is None:
            self.data["dimensionality"] = "CRYSTAL"

    # CRYSTAL's header line naming the group of a SLAB / POLYMER run, e.g.
    # " TWO-SIDED PLANE GROUP N. 80          :  P 6/M M M" (SLAB) or
    # " POLYMER GROUP N. 75                  :  P 65" (POLYMER). The line after
    # it, "CORRESPONDING SPACE GROUP ...", is the 3D group: never the deck's.
    # For a POLYMER it reads "CORRESPONDING SPACE GROUP : P 65", which
    # _extract_spacegroup maps to a 3D number (170 here). A MOLECULE run prints
    # " POINT  GROUP  N. 44                  :  -43M   OR  TD".
    _LOW_DIM_GROUP_LINES = {
        "SLAB": re.compile(r"TWO-SIDED PLANE GROUP N\.\s*(\d+)"),
        "POLYMER": re.compile(r"(?:POLYMER|ROD) GROUP N\.\s*(\d+)"),
        "MOLECULE": re.compile(r"POINT\s+GROUP\s+N\.\s*(\d+)"),
    }

    def _extract_low_dim_group(self, lines: List[str]) -> None:
        """Record the layer group (SLAB), rod group (POLYMER) or point group
        (MOLECULE) of the run.

        Sets ``layer_group`` / ``rod_group`` / ``point_group`` only when
        CRYSTAL printed it and it is in range; ``spacegroup`` is left as it was.
        """
        dim = self.data.get("dimensionality")
        if dim not in LOW_DIM_GROUPS:
            return
        key, top = LOW_DIM_GROUPS[dim]
        pattern = self._LOW_DIM_GROUP_LINES[dim]
        for line in lines:
            match = pattern.search(line)
            if match:
                group = int(match.group(1))
                if 1 <= group <= top:
                    self.data[key] = group
                return

    def _extract_geometry(self, content: str) -> None:
        """Extract optimized geometry from output"""
        lines = content.split("\n")

        # An ELASTIC, EOS or QHA run: every FINAL OPTIMIZED GEOMETRY is a
        # strained cell or volume. Its structure is the reference cell, the
        # input geometry block (mace/utils/calc_detection.py), or none.
        if mechanics_output_type(content):
            why = mechanics_reference_problem(content)
            if why:
                raise ValueError(why)
            ref_idx = next(i for i, line in enumerate(lines) if "GEOMETRY FOR WAVE FUNCTION" in line)
            self._extract_spacegroup(lines)
            self._extract_cell_parameters(lines, ref_idx)
            self._extract_coordinates(lines, ref_idx)
            return

        # Find FINAL OPTIMIZED GEOMETRY section
        final_geom_idx = None
        for i, line in enumerate(lines):
            if "FINAL OPTIMIZED GEOMETRY" in line and "DIMENSIONALITY" in line:
                final_geom_idx = i
                break

        if final_geom_idx is None:
            # Try alternative patterns
            for i, line in enumerate(lines):
                if "OPT END - CONVERGED" in line:
                    # Look for the geometry after this
                    for j in range(i, min(i + 50, len(lines))):
                        if (
                            "LATTICE PARAMETERS" in lines[j]
                            and "PRIMITIVE CELL" in lines[j]
                        ):
                            final_geom_idx = j - 2
                            break
                    break

        if final_geom_idx is None:
            # For single point calculations, look for initial geometry
            for i, line in enumerate(lines):
                if "GEOMETRY FOR WAVE FUNCTION" in line:
                    final_geom_idx = i
                    break

        if final_geom_idx is None:
            raise ValueError("Could not find geometry in output file")

        # Extract space group
        self._extract_spacegroup(lines)

        # Extract cell parameters
        self._extract_cell_parameters(lines, final_geom_idx)

        # Extract atomic coordinates
        self._extract_coordinates(lines, final_geom_idx)

    def _extract_spacegroup(self, lines: List[str]) -> None:
        """Extract space group number from Hermann-Mauguin symbol"""
        for i, line in enumerate(lines):
            if "SPACE GROUP" in line and ":" in line:
                # Extract the space group symbol after the colon
                parts = line.split(":")
                if len(parts) >= 2:
                    sg_symbol = parts[1].strip()

                    # Try to match in our symbol-to-number dictionary
                    if sg_symbol in SPACEGROUP_SYMBOL_TO_NUMBER:
                        self.data["spacegroup"] = SPACEGROUP_SYMBOL_TO_NUMBER[sg_symbol]
                        return

                    # Try alternative spellings (including CRYSTAL output format with spaces)
                    if sg_symbol in SPACEGROUP_ALTERNATIVES:
                        self.data["spacegroup"] = SPACEGROUP_ALTERNATIVES[sg_symbol]
                        return

                    # Try with spaces removed
                    sg_no_space = sg_symbol.replace(" ", "")
                    if sg_no_space in SPACEGROUP_SYMBOL_TO_NUMBER:
                        self.data["spacegroup"] = SPACEGROUP_SYMBOL_TO_NUMBER[sg_no_space]
                        return
                    
                    if sg_no_space in SPACEGROUP_ALTERNATIVES:
                        self.data["spacegroup"] = SPACEGROUP_ALTERNATIVES[sg_no_space]
                        return

                    if self.data.get("dimensionality") == "POLYMER":
                        # a chain's CORRESPONDING SPACE GROUP (P C M M) is CRYSTAL's z-oriented 3D symbol of its rod
                        # group, which _extract_low_dim_group reads: no space group of the deck
                        return
                    print(
                        f"Warning: Could not find space group number for symbol '{sg_symbol}'"
                    )

    def _extract_cell_parameters(self, lines: List[str], start_idx: int) -> None:
        """Extract unit cell parameters"""
        # Handle different dimensionalities
        if self.data["dimensionality"] == "MOLECULE":
            # No cell parameters for molecules
            return

        # Find the end of geometry block (look for "END" marker or end of file)
        # Large structures can have thousands of atoms, so we need a large search range
        end_idx = len(lines)
        for i in range(start_idx, len(lines)):
            if "TTTTTTTTTT END" in lines[i] or "EEEEEEEEEE TERMINATION" in lines[i]:
                end_idx = i
                break

        # Look for PRIMITIVE CELL (usually appears first, near start)
        for i in range(start_idx, min(start_idx + 100, end_idx)):
            if "PRIMITIVE CELL" in lines[i] and ("LATTICE PARAMETERS" in lines[i] or "CENTRING CODE" in lines[i]):
                # Skip to parameter line
                for j in range(i + 1, min(i + 10, end_idx)):
                    if (
                        "ALPHA" in lines[j]
                        and "BETA" in lines[j]
                        and "GAMMA" in lines[j]
                    ):
                        params = lines[j + 1].split()
                        if len(params) >= 6:
                            self.data["primitive_cell"] = params[:6]
                        break
                break

        # Look for CRYSTALLOGRAPHIC CELL (can be much further down for large structures)
        # Search the entire geometry block
        for i in range(start_idx, end_idx):
            if "CRYSTALLOGRAPHIC CELL" in lines[i] and "VOLUME" in lines[i]:
                # Skip to parameter line
                for j in range(i + 1, min(i + 10, end_idx)):
                    if (
                        "ALPHA" in lines[j]
                        and "BETA" in lines[j]
                        and "GAMMA" in lines[j]
                    ):
                        params = lines[j + 1].split()
                        if len(params) >= 6:
                            self.data["conventional_cell"] = params[:6]
                        break
                break

        # If no conventional cell found, use primitive
        if not self.data.get("conventional_cell") and self.data.get("primitive_cell"):
            self.data["conventional_cell"] = self.data["primitive_cell"]

        # Also try to extract lattice parameters from the optimized geometry section
        if not self.data.get("conventional_cell"):
            self._extract_optimized_cell_parameters(lines, start_idx)
    
    def _extract_optimized_cell_parameters(self, lines: List[str], start_idx: int) -> None:
        """Extract optimized lattice parameters from final geometry section"""
        # Look for optimized cell parameters near the final geometry
        for i in range(max(0, start_idx - 50), min(start_idx + 100, len(lines))):
            line = lines[i].strip()
            # Look for patterns like "LATTICE PARAMETERS (ANGSTROMS AND DEGREES)"
            if "LATTICE PARAMETERS" in line and ("ANGSTROM" in line or "DEGREE" in line):
                # Look for the parameter values in the next few lines
                for j in range(i + 1, min(i + 10, len(lines))):
                    parts = lines[j].strip().split()
                    if len(parts) >= 6:
                        try:
                            # Try to parse as 6 floating point numbers (a, b, c, alpha, beta, gamma)
                            params = [float(p) for p in parts[:6]]
                            self.data["conventional_cell"] = [str(p) for p in params]
                            return
                        except ValueError:
                            continue
            
            # Also look for simpler patterns with just lattice constants
            if ("A = " in line or "A=" in line) and ("B = " in line or "B=" in line):
                # Try to extract a, b, c values
                try:
                    a_match = re.search(r'A\s*=\s*([0-9.]+)', line)
                    b_match = re.search(r'B\s*=\s*([0-9.]+)', line)
                    c_match = re.search(r'C\s*=\s*([0-9.]+)', line)
                    if a_match and b_match and c_match:
                        a, b, c = a_match.group(1), b_match.group(1), c_match.group(1)
                        # Use default angles for simple cases
                        self.data["conventional_cell"] = [a, b, c, "90.0", "90.0", "90.0"]
                        return
                except:
                    continue

    def _extract_coordinates(self, lines: List[str], start_idx: int) -> None:
        """Extract atomic coordinates with symmetry information"""
        coordinates = []

        # Look for coordinates based on dimensionality
        if self.data["dimensionality"] == "MOLECULE":
            # Look for Cartesian coordinates in molecular calculations
            # Try "ATOMS IN THE ASYMMETRIC UNIT" first (optimized geometry format)
            for i in range(start_idx, min(start_idx + 200, len(lines))):
                if "ATOMS IN THE ASYMMETRIC UNIT" in lines[i]:
                    # Structure:
                    # i+0: "ATOMS IN THE ASYMMETRIC UNIT..."
                    # i+1: "ATOM  X(ANGSTROM)..." (column headers)
                    # i+2: "****..." (separator)
                    # i+3: first data line
                    j = i + 1
                    # Skip column headers and separator lines
                    while j < len(lines) and ("ATOM" in lines[j] or "*" in lines[j] or not lines[j].strip()):
                        j += 1
                    # Now read coordinate data
                    while j < len(lines):
                        parts = lines[j].split()
                        # Format: index T/F atom_num symbol x y z
                        if len(parts) >= 7 and parts[1] in ["T", "F"]:
                            try:
                                coord = {
                                    "atom_number": parts[2],
                                    "x": _numbers.fortran_token(parts[4]),
                                    "y": _numbers.fortran_token(parts[5]),
                                    "z": _numbers.fortran_token(parts[6]),
                                    "is_unique": True,  # Molecules typically have all atoms unique
                                    # CRYSTAL's own T/F column: the atoms a deck in the run's
                                    # point group lists (every atom in point group 1)
                                    "in_asymmetric_unit": parts[1] == "T",
                                }
                                coordinates.append(coord)
                            except (ValueError, IndexError):
                                break
                        elif not lines[j].strip():
                            # Empty line, continue
                            break
                        else:
                            break
                        j += 1
                    break

            # Fallback: Try "CARTESIAN COORDINATES" + "PRIMITIVE CELL" (old format)
            if not coordinates:
                for i in range(start_idx, min(start_idx + 200, len(lines))):
                    if "CARTESIAN COORDINATES" in lines[i] and "PRIMITIVE CELL" in lines[i]:
                        # Skip the header lines
                        j = i + 3
                        while j < len(lines):
                            parts = lines[j].split()
                            if len(parts) >= 6 and parts[1].isdigit():
                                try:
                                    coord = {
                                        "atom_number": parts[2],
                                        "x": _numbers.fortran_token(parts[3]),
                                        "y": _numbers.fortran_token(parts[4]),
                                        "z": _numbers.fortran_token(parts[5]),
                                        "is_unique": True,
                                    }
                                    coordinates.append(coord)
                                except:
                                    break
                            else:
                                break
                            j += 1
                        break
        else:
            # For periodic systems, extract BOTH primitive and crystallographic coordinates
            # Default mode uses primitive (all atoms), preserve-symmetry uses crystallographic

            # Find the end of geometry block for proper search range
            end_idx = len(lines)
            for i in range(start_idx, len(lines)):
                if "TTTTTTTTTT END" in lines[i] or "EEEEEEEEEE TERMINATION" in lines[i]:
                    end_idx = i
                    break

            # Extract PRIMITIVE coordinates from "ATOMS IN THE ASYMMETRIC UNIT" (near start)
            for i in range(start_idx, min(start_idx + 100, end_idx)):
                if "ATOMS IN THE ASYMMETRIC UNIT" in lines[i]:
                    j = i + 1
                    # Skip to data (past header and asterisk line)
                    while j < end_idx and "***" not in lines[j]:
                        j += 1
                    j += 1  # Skip asterisk line
                    while j < end_idx:
                        parts = lines[j].split()
                        if len(parts) >= 7 and parts[1] in ["T", "F"]:
                            try:
                                coord = {
                                    "atom_number": parts[2],
                                    "x": _numbers.fortran_token(parts[4]),
                                    "y": _numbers.fortran_token(parts[5]),
                                    "z": _numbers.fortran_token(parts[6]),
                                    "is_unique": parts[1] == "T",
                                }
                                coordinates.append(coord)
                            except (ValueError, IndexError):
                                break
                        elif len(parts) < 6 or not lines[j].strip():
                            break
                        j += 1
                    break

            # Store primitive coordinates as default
            self.data["primitive_coordinates"] = coordinates.copy()

            # Extract CRYSTALLOGRAPHIC coordinates (search entire geometry block)
            crystallographic_coords = []
            for i in range(start_idx, end_idx):
                if "COORDINATES IN THE CRYSTALLOGRAPHIC CELL" in lines[i]:
                    j = i + 1
                    # Skip to data (past header and asterisk line)
                    while j < end_idx and "***" not in lines[j]:
                        j += 1
                    j += 1  # Skip asterisk line
                    while j < end_idx:
                        parts = lines[j].split()
                        if len(parts) >= 7 and parts[1] in ["T", "F"]:
                            try:
                                coord = {
                                    "atom_number": parts[2],
                                    "x": _numbers.fortran_token(parts[4]),
                                    "y": _numbers.fortran_token(parts[5]),
                                    "z": _numbers.fortran_token(parts[6]),
                                    "is_unique": parts[1] == "T",
                                }
                                crystallographic_coords.append(coord)
                            except (ValueError, IndexError):
                                break
                        elif len(parts) < 6 or not lines[j].strip():
                            break
                        j += 1
                    break

            # Store crystallographic coordinates separately
            self.data["crystallographic_coordinates"] = crystallographic_coords

        self.data["coordinates"] = coordinates

    def _extract_settings(self, lines: List[str]) -> None:
        """Extract calculation settings from output"""
        # Extract DFT functional and check for 3C methods
        self._extract_functional(lines)

        # Extract basis set
        self._extract_basis_set(lines)

        # Extract tolerances
        self._extract_tolerances(lines)

        # Extract SCF settings
        self._extract_scf_settings(lines)

        # Extract k-points
        self._extract_kpoints(lines)

        # Check for spin polarization: CRYSTAL's own report of it. Any line
        # containing "SPIN" also matched the echoed title (a file name) and
        # records such as "SUMMED SPIN DENSITY".
        self.data["spin_polarized"] = any(
            "SPIN POLARIZED" in line
            or ("TYPE OF CALCULATION" in line and "UNRESTRICTED" in line)
            for line in lines
        )

        # Extract DFT grid
        self._extract_dft_grid(lines)

        # Check for dispersion correction
        self._extract_dispersion(lines)

        # Check for smearing
        self._extract_smearing(lines)

    # " INFORMATION **** HFC_INPUT **** PERFORM HF-3c CALCULATION" (or
    # "PERFORM HFsol-3c CALCULATION") after the input, " HF-3C(V) METHOD" /
    # " HFsol-3C METHOD" heading the corrections at the end (CRYSTAL23 outputs)
    _HF3C_LINE = re.compile(r"PERFORM (HF-3c|HFsol-3c) CALCULATION|^\s*(HF-3C\(V\)|HFsol-3C) METHOD\s*$")

    def _extract_functional(self, lines: List[str]) -> None:
        """Extract DFT functional including 3C methods - IMPROVED VERSION"""
        
        # First check if this is a DFT calculation by looking for KOHN-SHAM
        is_dft = False
        for line in lines:
            if "KOHN-SHAM HAMILTONIAN" in line:
                is_dft = True
                break
        
        # If not DFT, check for Hartree-Fock methods
        if not is_dft:
            # HF-3c and HFsol-3c (HF3C / HFSOL3C after the basis set, manual
            # pp. 158, 162): CRYSTAL names the method only on these lines; their
            # TYPE OF CALCULATION line reads RESTRICTED CLOSED SHELL as for RHF
            for line in lines:
                m = self._HF3C_LINE.search(line)
                if m:
                    method = (m.group(1) or m.group(2)).upper()
                    self.data["functional"] = "HFSOL3C" if method.startswith("HFSOL") else "HF3C"
                    self.data["is_3c_method"] = True
                    return
            for i, line in enumerate(lines):
                if "TYPE OF CALCULATION" in line:
                    if "RESTRICTED CLOSED SHELL" in line:
                        self.data["functional"] = "RHF"
                        return
                    elif "UNRESTRICTED OPEN SHELL" in line:
                        self.data["functional"] = "UHF"
                        return
                    elif "RESTRICTED OPEN SHELL" in line:
                        self.data["functional"] = "ROHF"
                        for later in lines:          # "ALPHA-BETA ELECTRONS LOCKED TO   2 UNTIL THE END OF THE SCF"
                            if "ALPHA-BETA ELECTRONS LOCKED TO" in later:
                                try:
                                    self.data["rohf_spin"] = int(later.split("LOCKED TO")[1].split()[0])
                                except (IndexError, ValueError):
                                    pass
                                break
                        return
                    elif "HF-3c" in line:
                        self.data["functional"] = "HF3C"
                        self.data["is_3c_method"] = True
                        return
                    elif "HFSOL-3c" in line:
                        self.data["functional"] = "HFSOL3C"
                        self.data["is_3c_method"] = True
                        return
        
        # Look for DFT functional information
        functional_found = False
        printed_xc = None
        
        for i, line in enumerate(lines):
            # Check for CRYSTAL23 format: (EXCHANGE)[CORRELATION] FUNCTIONAL:
            if "(EXCHANGE)[CORRELATION] FUNCTIONAL:" in line:
                # Try to extract functional using regex pattern
                import re
                func_match = re.search(r'FUNCTIONAL:\(([^)]+)\)\[([^\]]+)\]', line)
                if func_match:
                    exchange_part = func_match.group(1).strip()
                    correlation_part = func_match.group(2).strip()
                    printed_xc = f"({exchange_part})[{correlation_part}]"
                    
                    # Map common functional names based on exchange/correlation parts
                    if "PBEsol" in exchange_part or "PBEsol" in correlation_part:
                        self.data["functional"] = "PBESOL"
                        functional_found = True
                    elif "PERDEW-BURKE-ERNZERHOF" in exchange_part or "PERDEW-BURKE-ERNZERHOF" in correlation_part:
                        self.data["functional"] = "PBE"
                        functional_found = True
                    elif "BECKE 88" in exchange_part and "LEE-YANG-PARR" in correlation_part:
                        self.data["functional"] = "BLYP"
                        functional_found = True
                    elif "B3LYP" in exchange_part:
                        self.data["functional"] = "B3LYP"
                        functional_found = True
                    elif "PBE0" in exchange_part:
                        self.data["functional"] = "PBE0"
                        functional_found = True
                    elif "HSE06" in exchange_part:
                        self.data["functional"] = "HSE06"
                        functional_found = True
                    elif "HSEsol" in exchange_part:
                        self.data["functional"] = "HSEsol"
                        functional_found = True
                    elif "B97-3c" in exchange_part:
                        self.data["functional"] = "B97-3C"
                        self.data["is_3c_method"] = True
                        functional_found = True
                    elif "PBEh-3c" in exchange_part:
                        self.data["functional"] = "PBEH3C"
                        self.data["is_3c_method"] = True
                        functional_found = True
                    elif "HSE-3c" in exchange_part:
                        self.data["functional"] = "HSE3C"
                        self.data["is_3c_method"] = True
                        functional_found = True
                    elif "HSEsol-3c" in exchange_part:
                        self.data["functional"] = "HSESOL3C"
                        self.data["is_3c_method"] = True
                        functional_found = True
                    elif "PBEsol0-3c" in exchange_part:
                        self.data["functional"] = "PBESOL03C"
                        self.data["is_3c_method"] = True
                        functional_found = True
                    elif "WU-COHEN" in exchange_part and "LEE-YANG-PARR" in correlation_part:
                        self.data["functional"] = "WC1LYP"
                        functional_found = True
                    elif "WU-COHEN" in exchange_part and "PERDEW-WANG" in correlation_part:
                        self.data["functional"] = "B1WC"
                        functional_found = True
                    elif "B97" in exchange_part:
                        self.data["functional"] = "B97"
                        functional_found = True
                    elif "SCAN" in exchange_part:
                        if "r2SCAN" in exchange_part:
                            self.data["functional"] = "r2SCAN"
                        else:
                            self.data["functional"] = "SCAN"
                        functional_found = True
                    elif "M05" in exchange_part or "M06" in exchange_part:
                        # Extract M0X functionals
                        self.data["functional"] = exchange_part.replace("-", "")
                        functional_found = True
                    # Add more mappings as needed
                    
                # Fallback to old checks if regex fails
                elif "PERDEW-BURKE-ERNZERHOF" in line:
                    self.data["functional"] = "PBE"
                    functional_found = True
                elif "BECKE 88" in line and "LEE-YANG-PARR" in line:
                    self.data["functional"] = "BLYP"
                    functional_found = True
                elif "B3LYP" in line:
                    self.data["functional"] = "B3LYP"
                    functional_found = True
                elif "PBE0" in line:
                    self.data["functional"] = "PBE0"
                    functional_found = True
                elif "HSE06" in line:
                    self.data["functional"] = "HSE06"
                    functional_found = True
                    
            # Check for exchange-correlation functional section (older format)
            elif "EXCHANGE-CORRELATION FUNCTIONAL" in line:
                # Look for the functional name in the next few lines
                for j in range(i + 1, min(i + 5, len(lines))):
                    if "PERDEW-BURKE-ERNZERHOF(PBE)" in lines[j]:
                        self.data["functional"] = "PBE"
                        functional_found = True
                        break
                    elif "BECKE 88" in lines[j] and "LEE-YANG-PARR" in lines[j + 1] if j + 1 < len(lines) else False:
                        self.data["functional"] = "BLYP"
                        functional_found = True
                        break
                    elif "PERDEW-WANG" in lines[j]:
                        self.data["functional"] = "PW91"
                        functional_found = True
                        break
                    elif "B3LYP" in lines[j]:
                        self.data["functional"] = "B3LYP"
                        functional_found = True
                        break
                    elif "PBE0" in lines[j]:
                        self.data["functional"] = "PBE0"
                        functional_found = True
                        break
                    elif "HSE06" in lines[j]:
                        self.data["functional"] = "HSE06"
                        functional_found = True
                        break
                        
            # Check for 3C methods (only if not already found)
            elif ("PBEh-3c" in line or "PBEH3C" in line) and not functional_found:
                self.data["functional"] = "PBEH3C"
                self.data["is_3c_method"] = True
                return
            elif ("HSE-3c" in line or "HSE3C" in line) and not functional_found:
                self.data["functional"] = "HSE3C"
                self.data["is_3c_method"] = True
                return
            elif ("B97-3c" in line or "B973C" in line) and not functional_found:
                self.data["functional"] = "B973C"
                self.data["is_3c_method"] = True
                return
            elif ("PBEsol0-3c" in line or "PBESOL03C" in line) and not functional_found:
                self.data["functional"] = "PBESOL03C"
                self.data["is_3c_method"] = True
                return
            elif ("HSEsol-3c" in line or "HSESOL3C" in line) and not functional_found:
                self.data["functional"] = "HSESOL3C"
                self.data["is_3c_method"] = True
                return
            elif ("r2SCAN-3c" in line or "R2SCAN3C" in line) and not functional_found:
                self.data["functional"] = "R2SCAN3C"
                self.data["is_3c_method"] = True
                return
        
        # A functional line none of the mappings above knows: keep what CRYSTAL
        # printed, so the user can be told what the parent ran.
        if is_dft and not self.data.get("functional") and printed_xc:
            self.data["unrecognised_functional"] = printed_xc
            self.data["unrecognised_functional_source"] = "output"

        # Upgrade GGA names to their hybrid counterparts when the output
        # declares Fock exchange: CRYSTAL prints the same
        # (EXCHANGE)[CORRELATION] line for B3LYP and BLYP (PBE0 and PBE...),
        # so without this check every B3LYP output re-emitted as BLYP when
        # no original .d12 was available.
        hybrid_map = {"BLYP": "B3LYP", "PBE": "PBE0", "PBESOL": "PBESOL0"}
        if self.data.get("functional") in hybrid_map:
            for line in lines:
                if "PERCENTAGE OF FOCK EXCHANGE" in line:
                    try:
                        pct = float(line.split()[-1])
                    except (ValueError, IndexError):
                        break
                    if pct > 0:
                        self.data["functional"] = hybrid_map[self.data["functional"]]
                    break

        # After extracting functional, check if D3 dispersion is used
        # and append -D3 to the functional name
        if functional_found and self.data.get("functional"):
            # Check for dispersion correction after we have the functional
            for line in lines:
                if "GRIMME DISPERSION CORRECTION (VERSION D3)" in line or "GRIMME D3" in line:
                    self.data["dispersion"] = True
                    # Append -D3 to functional name if not already present
                    if not self.data["functional"].endswith("-D3"):
                        self.data["functional"] = self.data["functional"] + "-D3"
                    break

    def _extract_basis_set(self, lines: List[str]) -> None:
        """Extract basis set information"""
        # Check for "Loading internal basis set:" pattern first (CRYSTAL23 format)
        for i, line in enumerate(lines):
            if "Loading internal basis set:" in line:
                # Extract basis set name after colon
                parts = line.split(":", 1)
                if len(parts) > 1:
                    basis_name = parts[1].strip()
                    if basis_name:
                        self.data["basis_set"] = basis_name
                        self.data["basis_set_type"] = "INTERNAL"
                        return
        
        # First check in the input echo section (most reliable)
        in_input_echo = False
        for i, line in enumerate(lines):
            # Look for input echo markers
            if "*                               CRYSTAL" in line:
                in_input_echo = True
            elif "HAMILTONIAN" in line and "INFORMATION" in line:
                in_input_echo = False
                
            if in_input_echo and "BASISSET" in line and i + 1 < len(lines):
                # The basis set name is typically on the next line
                basis_name = lines[i + 1].strip()
                if basis_name and not basis_name.startswith("*"):
                    self.data["basis_set"] = basis_name
                    self.data["basis_set_type"] = "INTERNAL"
                    return
        
        # Check for TYPE OF BASIS SET line
        for i, line in enumerate(lines):
            if "TYPE OF BASIS SET:" in line:
                if "MOLECULAR ORBITALS FROM OTHER CALCULATION" in line or "GUESSP" in line:
                    # This is a SP calculation using wavefunctions from previous calc
                    # Try to extract the original basis set from input echo
                    self.data["basis_set_type"] = "GUESSP"
                    # The actual basis set might still be in the input echo
                    continue
                elif ":" in line:
                    # Extract basis set name after colon
                    basis_name = line.split(":", 1)[1].strip()
                    if basis_name:
                        self.data["basis_set"] = basis_name
                        self.data["basis_set_type"] = "INTERNAL"
                        return
        
        # If not found in input echo, look in BASIS SET INFORMATION section
        for i, line in enumerate(lines):
            if "BASIS SET INFORMATION" in line:
                # Look for internal or external basis set
                for j in range(i, min(i + 20, len(lines))):
                    if "ADOPTED BASIS SET" in lines[j]:
                        basis_name = lines[j].split(":")[-1].strip()
                        if basis_name:
                            self.data["basis_set"] = basis_name
                            self.data["basis_set_type"] = "INTERNAL"
                            return
                    elif "EXTERNAL" in lines[j] and "BASIS" in lines[j]:
                        self.data["basis_set_type"] = "EXTERNAL"
                        # Try to extract path
                        for k in range(j, min(j + 10, len(lines))):
                            if "DIRECTORY" in lines[k] or "PATH" in lines[k]:
                                path = lines[k].split(":")[-1].strip()
                                if path:
                                    self.data["basis_set"] = path
                                return

    def _extract_tolerances(self, lines: List[str]) -> None:
        """Extract tolerance settings"""
        # Initialize with default values to prevent KeyError
        if "tolerances" not in self.data:
            self.data["tolerances"] = {}
        
        # Look for the actual TOLINTEG values in the output format
        # They appear as:
        # N. OF ATOMS PER CELL         2  COULOMB OVERLAP TOL         (T1) 10**   -7
        # NUMBER OF SHELLS            16  COULOMB PENETRATION TOL     (T2) 10**   -7
        # NUMBER OF AO                36  EXCHANGE OVERLAP TOL        (T3) 10**   20
        # N. OF ELECTRONS PER CELL    12  EXCHANGE PSEUDO OVP (F(G))  (T4) 10**   20
        # CORE ELECTRONS PER CELL      4  EXCHANGE PSEUDO OVP (P(G))  (T5) 10**   20
        
        tolinteg_values = []
        for i, line in enumerate(lines):
            # Skip INFORMATION lines that contain TOLINTEG
            if line.startswith(" INFORMATION") and "TOLINTEG" in line:
                continue
                
            # Extract T1-T5 values
            if "COULOMB OVERLAP TOL" in line and "(T1)" in line:
                match = re.search(r"\(T1\)\s*10\*\*\s*(-?\d+)", line)
                if match:
                    tolinteg_values.append(match.group(1))
            elif "COULOMB PENETRATION TOL" in line and "(T2)" in line:
                match = re.search(r"\(T2\)\s*10\*\*\s*(-?\d+)", line)
                if match:
                    tolinteg_values.append(match.group(1))
            elif "EXCHANGE OVERLAP TOL" in line and "(T3)" in line:
                match = re.search(r"\(T3\)\s*10\*\*\s*(-?\d+)", line)
                if match:
                    tolinteg_values.append(match.group(1))
            elif "EXCHANGE PSEUDO OVP (F(G))" in line and "(T4)" in line:
                match = re.search(r"\(T4\)\s*10\*\*\s*(-?\d+)", line)
                if match:
                    tolinteg_values.append(match.group(1))
            elif "EXCHANGE PSEUDO OVP (P(G))" in line and "(T5)" in line:
                match = re.search(r"\(T5\)\s*10\*\*\s*(-?\d+)", line)
                if match:
                    tolinteg_values.append(match.group(1))
                    
            # Also look for TOLDEE
            elif "TOLDEE" in line and "SCF TOL ON TOTAL ENERGY SET TO" in line:
                match = re.search(r"SCF TOL ON TOTAL ENERGY SET TO\s*(\d+)", line)
                if match:
                    self.data["tolerances"]["TOLDEE"] = int(match.group(1))
        
        # If we found all 5 TOLINTEG values, store them
        if len(tolinteg_values) == 5:
            # In CRYSTAL output "10** -7" means a 10^-7 tolerance, written
            # as "7" in input files. POSITIVE exponents (pure-DFT runs print
            # "10**  20" for T3-T5: exchange screening disabled) are NOT
            # tolerances — abs()'ing them re-emitted absurd "7 7 20 20 20"
            # inputs. Keep the real (negative) exponents and substitute the
            # per-position default only for disabled slots, so a custom T1/T2
            # (e.g. "9 9 ...") survives regeneration instead of the whole
            # quintet silently reverting to the "7 7 7 7 14" default.
            defaults = ["7", "7", "7", "7", "14"]
            exponents = []
            valid = True
            for pos, val in enumerate(tolinteg_values):
                try:
                    num = int(val)
                except ValueError:
                    valid = False
                    break
                exponents.append(str(-num) if num < 0 else defaults[pos])
            if valid:
                self.data["tolerances"]["TOLINTEG"] = " ".join(exponents)

    def _extract_scf_settings(self, lines: List[str]) -> None:
        """Extract SCF settings"""
        for i, line in enumerate(lines):
            if "MIXING SCHEME" in line:
                if "DIIS" in line:
                    self.data["scf_settings"]["method"] = "DIIS"
                elif "BROYDEN" in line:
                    self.data["scf_settings"]["method"] = "BROYDEN"
                elif "ANDERSON" in line:
                    self.data["scf_settings"]["method"] = "ANDERSON"
            elif "FMIXING" in line:
                match = re.search(r"FMIXING\s*=?\s*(\d+)", line)
                if match:
                    self.data["scf_settings"]["fmixing"] = int(match.group(1))
            elif "MAXCYCLE" in line and "SCF" in line:
                match = re.search(r"MAXCYCLE\s*=?\s*(\d+)", line)
                if match:
                    self.data["scf_settings"]["maxcycle"] = int(match.group(1))

    def _extract_kpoints(self, lines: List[str]) -> None:
        """Extract k-point information"""
        for i, line in enumerate(lines):
            if "SHRINK FACTORS" in line:
                # Next line typically has the k-point info
                if i + 1 < len(lines):
                    parts = lines[i + 1].split()
                    if parts and parts[0].isdigit():
                        self.data["k_points"] = int(parts[0])

    def _extract_dft_grid(self, lines: List[str]) -> None:
        """Extract DFT integration grid"""
        for i, line in enumerate(lines):
            if "INTEGRATION GRID" in line:
                if "XLGRID" in line:
                    self.data["dft_grid"] = "XLGRID"
                elif "LGRID" in line:
                    self.data["dft_grid"] = "LGRID"
                elif "DEFAULT" in line or "STANDARD" in line:
                    self.data["dft_grid"] = "DEFAULT"

    def _extract_dispersion(self, lines: List[str]) -> None:
        """Check for dispersion correction"""
        # 3c composite methods (HSEsol-3c, PBEh-3c, ...) carry their own D3 and
        # gCP terms, so their output always prints the "DFT-D3-GCP DISPERSION"
        # block. That is part of the method, not an added dispersion keyword:
        # appending "-D3" turned HSESOL3C into "HSESOL3C-D3" in every child deck.
        functional = (self.data.get("functional") or "").upper()
        if self.data.get("is_3c_method") or functional.endswith("3C"):
            return
        for line in lines:
            if "GRIMME D3" in line or "DFT-D3" in line or "DISPERSION CORRECTION DFT-D3" in line:
                self.data["dispersion"] = True
                # If we have a functional, append -D3 to it
                if self.data.get("functional") and not self.data["functional"].endswith("-D3"):
                    self.data["functional"] = self.data["functional"] + "-D3"
                return

    def _extract_smearing(self, lines: List[str]) -> None:
        """Extract Fermi smearing information"""
        for i, line in enumerate(lines):
            if "FERMI SMEARING" in line:
                self.data["smearing"] = True
                # Try to extract smearing width
                match = re.search(r"WIDTH\s*=?\s*([0-9.]+)", line)
                if match:
                    self.data["smearing_width"] = float(match.group(1))
