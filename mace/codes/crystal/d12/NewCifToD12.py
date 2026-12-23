#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIF to D12 Converter for CRYSTAL23
----------------------------------
This script converts CIF files to D12 input files for CRYSTAL23 with multiple options
for calculation type, basis sets, functionals, and other computational parameters.

DESCRIPTION:
    This tool automates the process of converting CIF files to D12 input files for CRYSTAL23
    quantum chemical calculations. It allows customization of calculation types (single point,
    geometry optimization, frequency), basis sets, DFT functionals, and many other parameters.

REQUIRED PACKAGES:
    - numpy
    - ase (Atomic Simulation Environment)
    - spglib (Optional, for symmetry detection)

INSTALLATION:
    Using conda:
        conda install -c conda-forge numpy ase spglib

    Using pip:
        pip install numpy ase spglib

USAGE:
    1. Basic usage (interactive mode):
       python NewCifToD12.py --cif-dir /path/to/cif/files

    2. Save options for batch processing:
       python NewCifToD12.py --save-options --options-file my_settings.json

    3. Run in batch mode with saved options:
       python NewCifToD12.py --batch --options-file my_settings.json --cif-dir /path/to/cif/files

       The options file is either the one step 2 saves or a configuration
       file such as example_configs/standard_dft_opt.json (the
       {"version", "type", "configuration"} wrapper is unwrapped and its
       opt2d12-style keys are mapped; see d12_config.config_to_cif_options).
       Batch mode never reads the terminal. Symmetry comes from the file:
         symmetry_handling    "CIF" (default) | "SPGLIB" | "P1"
         write_only_unique    true (default): write the asymmetric unit
         symmetry_tolerance   1e-5 (default): spglib symprec
       These defaults are the interactive prompts' defaults. Where the
       interactive run would ask, batch mode takes the prompt's default: a
       structure whose spglib space group differs from the CIF's keeps the
       CIF's group with the CIF's own atom records, and one whose atoms are all symmetry-unique is written whole.

    4. Specify output directory:
       python NewCifToD12.py --cif-dir /path/to/cif/files --output-dir /path/to/output

CONFIGURATION:
    ** IMPORTANT: Before running, modify the path constants at the top of this script **

    DEFAULT_DZ_PATH = "./full.basis.doublezeta/"  # Path to DZVP-REV2 external basis set
    DEFAULT_TZ_PATH = "./full.basis.triplezeta/"  # Path to TZVP-REV2 external basis set

    Update these paths to point to your basis set directories on your system.

AUTHOR:
    Original script by Marcus Djokic
"""

import hashlib
import os
import re
import sys
import glob
import argparse
import numpy as np
import json
from typing import List, NamedTuple, Optional, Tuple


# Import from new modular structure
from .d12_constants import (
    # Constants
    ELEMENT_SYMBOLS,
    SYMBOL_TO_NUMBER,
    SPACEGROUP_SYMBOLS,
    DEFAULT_SETTINGS,
    DEFAULT_OPT_SETTINGS,
    DEFAULT_TOLERANCES,
    DEFAULT_FREQ_SETTINGS,
    FUNCTIONAL_CATEGORIES,
    COMMON_FUNCTIONALS,
    D3_FUNCTIONALS,
    DFT_GRID_OPTIONS,
    DISPERSION_OPTIONS,
    SMEARING_OPTIONS,
    PRINT_OPTIONS,
    MULTI_ORIGIN_SPACEGROUPS,
    ATOMIC_NUMBER_TO_SYMBOL,
    ECP_ELEMENTS_EXTERNAL,
    LAYER_GROUP_FROM_SPACEGROUP,
    LAYER_GROUP_ROWS,
    ROD_GROUP_FROM_SPACEGROUP,
    LAYER_GROUP_CANDIDATES,
    ROD_GROUP_CANDIDATES,
    LAYER_GROUPS_POLAR_IN_Z,
    LAYER_GROUP_ORIGIN_TOL_FRAC,
    ROD_GROUPS_FREE_OF_AXIS_OPERATIONS,
    slab_k_points,
    # Utility functions
    yes_no_prompt,
    get_valid_input,
    safe_float,
    safe_int,
    check_layer_group_cell,
    generate_unit_cell_line,
    read_basis_file,
    generate_k_points,
    check_basis_set_compatibility,
    basis_family_name,
    hf3c_metal_warning,
    get_user_input,
    # Configuration functions (from merged d12_config_common)
    configure_tolerances,
    configure_scf_settings,
    select_basis_set,
    configure_dft_grid,
    default_grid_for,
    describe_opt_type,
    configure_dispersion,
    configure_spin_polarization,
    configure_smearing,
)
from .d12_calc_freq import (
    get_advanced_frequency_settings,
    write_frequency_section,
    phonon_dispersion_refusal,
    PhononDispersionRefused,
    gamma_only_phonon_dos,
    crystal_system_with_lattice,
)
from .d12_calc_basic import write_optimization_section, configure_single_point
from .basis_file_check import BasisFileError
from .d12_writer import (
    write_basis_block,
    write_optimization_block,
    write_frequency_block,
    write_properties_block,
    write_print_options,
    write_k_points,
    write_spin_settings,
    write_smearing_settings,
    write_minimal_raman_section,
    write_dft_section,
    write_basis_set_section,
    atomic_deck,
)
from .d12_config import config_to_cif_options, resolve_d12_config_path
from . import menu_nav
from .d12_interactive import (
    display_default_settings,
    get_calculation_options_new,
    configure_symmetry_handling,
    configure_print_options,
    save_options_to_file,
    load_options_from_file,
    resolve_hf_default,
    scratch_defaults,
)

# Import MACE configuration for paths
import sys
from pathlib import Path

# Try to import from mace_config first
try:
    sys.path.insert(0, str(Path(__file__).parents[4]))
    from mace_config import BASIS_DOUBLEZETA_DIR, BASIS_TRIPLEZETA_DIR

    # Use absolute paths from config
    DEFAULT_DZ_PATH = str(BASIS_DOUBLEZETA_DIR) + "/"
    DEFAULT_TZ_PATH = str(BASIS_TRIPLEZETA_DIR) + "/"
except ImportError:
    # Fallback to local paths relative to this script
    DEFAULT_DZ_PATH = (
        "./basis_sets/full.basis.doublezeta/"  # DZVP-REV2 external basis set directory
    )
    DEFAULT_TZ_PATH = (
        "./basis_sets/full.basis.triplezeta/"  # TZVP-REV2 external basis set directory
    )

# Import write_scf_section from d12_writer
from .d12_writer import write_scf_section, DEFAULT_SPINLOCK_CYCLES
from .soc_ecp import SocDeckBuffer, cif_metal_warning_once, deck_has_smear
from .soc_ecp import charge_records_refusal as soc_charge_records_refusal

# MACE visual layer (ui facade; decision 24: imported plainly, _mace_path found the package).
from mace.utils import ui
from mace.utils import helpfmt

def read(*args, **kwargs):
    """ase.io.read, imported when a CIF is read: without ase, `mace convert
    --help` still answers (main() says what is missing before converting).

    A CIF goes through mace.utils.cif_symbols, so an all-caps "BI" is
    bismuth, not boron (ase alone takes the first capital letter)."""
    setting = kwargs.pop("setting", None)
    if len(args) == 1 and kwargs == {"format": "cif"}:
        from mace.utils.cif_symbols import read_cif
        return read_cif(args[0], setting=setting)
    from ase.io import read as ase_read

    return ase_read(*args, **kwargs)


# Try to import spglib for symmetry operations
try:
    import spglib
    from .spglib_compat import attribute_dataset

    SPGLIB_AVAILABLE = True
except ImportError:
    SPGLIB_AVAILABLE = False
    ui.warn("Warning: spglib not found. Symmetry reduction features will be limited.")
    ui.print("Install spglib for full symmetry functionality: pip install spglib")


class _MissingSpaceGroup(ValueError):
    """A CIF names no space group and there is no one to ask."""


def parse_cif(cif_file, interactive=None, cif_setting=None):
    """
    Parse a CIF file to extract crystallographic data

    Args:
        cif_file (str): Path to the CIF file
        interactive (bool, optional): may the user be asked for a missing
            space group (default: only when stdin is a terminal)
        cif_setting (str, optional): the setting a CIF without symmetry
            operators is in, instead of the one the file names
            (mace.utils.setting.forced_entry's values)

    Returns:
        dict: Extracted crystallographic data
    """
    if interactive is None:
        interactive = sys.stdin.isatty()
    try:
        # Try reading with ASE first
        atoms = read(cif_file, format="cif") if cif_setting is None else \
            read(cif_file, format="cif", setting=cif_setting)
        cell_params = atoms.get_cell_lengths_and_angles()
        a, b, c = cell_params[:3]
        alpha, beta, gamma = cell_params[3:]

        # Get atomic positions and symbols
        positions = atoms.get_scaled_positions()
        symbols = atoms.get_chemical_symbols()

        # Get space group number if available
        spacegroup = None
        cif_symmetry_name = None

        # First try to get from ASE info
        if hasattr(atoms, "info") and "spacegroup" in atoms.info:
            spacegroup = atoms.info["spacegroup"].no

        # If not available, try to parse from CIF file directly
        if spacegroup is None:
            with open(cif_file, "r") as f:
                cif_content = f.read()

                # Look for International Tables number
                import re

                sg_match = re.search(
                    r"_symmetry_Int_Tables_number\s+(\d+)", cif_content
                )
                if sg_match:
                    spacegroup = int(sg_match.group(1))

                # Also get the H-M symbol if available for reference
                hm_match = re.search(
                    r'_symmetry_space_group_name_H-M\s+[\'"](.*?)[\'"]', cif_content
                )
                if hm_match:
                    cif_symmetry_name = hm_match.group(1)

        # If still not found, prompt user
        if spacegroup is None:
            ui.warn(f"Warning: Space group not found in {cif_file}")
            if cif_symmetry_name:
                ui.print(f"Found Hermann-Mauguin symbol: {cif_symmetry_name}")
            if not interactive:
                raise _MissingSpaceGroup(
                    f"{cif_file} names no space group and batch mode cannot "
                    f"ask for one - add _symmetry_Int_Tables_number to the CIF"
                )
            try:
                spacegroup = int(input("Please enter the space group number: "))
            except EOFError:
                raise _MissingSpaceGroup(
                    f"{cif_file} names no space group and the input ended "
                    f"before one was given (end of input) - add "
                    f"_symmetry_Int_Tables_number to the CIF"
                )

        # Convert symbols to atomic numbers
        atomic_numbers = []
        for sym in symbols:
            atomic_num = SYMBOL_TO_NUMBER.get(sym)
            if atomic_num is None:
                raise ValueError(f"Unknown element symbol '{sym}' in CIF file")
            atomic_numbers.append(atomic_num)

        # Keep the raw _atom_site_ records too: per the CIF spec they are the
        # asymmetric unit, while ASE's positions above are the full
        # symmetry-expanded cell. Reduction falls back on them when spglib
        # is unavailable.
        raw_records = _parse_cif_atom_site_records(cif_file)

        # The CIF's own operators, in the CIF's own setting. A SLAB deck uses
        # them to tell which of these atoms its layer group relates.
        cif_symops = None
        if hasattr(atoms, "info") and "spacegroup" in atoms.info:
            try:
                cif_symops = [
                    (np.array(rot).tolist(), np.array(trans).tolist())
                    for rot, trans in atoms.info["spacegroup"].get_symop()
                ]
            except Exception:
                cif_symops = None

        # A space group with two origins: which one the CIF's coordinates
        # use (its operators, its tags, else its atoms), and ASE's expansion
        # redone in that origin when ASE took the other (it takes origin
        # choice 1 whenever the CIF lists no operators).
        lists_symops = _cif_lists_symops(cif_file)
        origin_choice, origin_source = resolve_cif_origin(
            cif_file, spacegroup, raw_records, (a, b, c, alpha, beta, gamma),
            cif_symops, lists_symops)
        if origin_choice is not None:
            ase_setting = getattr(atoms.info.get("spacegroup"), "setting", 1)
            if not lists_symops and raw_records and origin_choice != ase_setting:
                expanded = _expand_in_origin(raw_records[0], raw_records[1], spacegroup,
                                             (a, b, c, alpha, beta, gamma), origin_choice)
                symbols = expanded.get_chemical_symbols()
                positions = expanded.get_scaled_positions()
                atomic_numbers = [SYMBOL_TO_NUMBER[s] for s in symbols]
            ui.print(f"Origin choice {origin_choice} of space group {spacegroup} "
                     f"(from {origin_source})")

        return {
            "a": a,
            "b": b,
            "c": c,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "spacegroup": spacegroup,
            "cif_origin_choice": origin_choice,
            "cif_origin_source": origin_source,
            "cif_symmetry_name": cif_symmetry_name,
            "atomic_numbers": atomic_numbers,
            "symbols": symbols,
            "positions": positions,
            "cif_atom_symbols": raw_records[0] if raw_records else None,
            "cif_atom_positions": raw_records[1] if raw_records else None,
            "cif_symops": cif_symops,
            "cif_lists_symops": lists_symops,
            "name": os.path.basename(cif_file).replace(".cif", ""),
        }

    except (_MissingSpaceGroup, AmbiguousOriginError, _reader_refusal(), _not_finite(), _cut_short()):
        raise
    except Exception as e:
        # If ASE fails, use manual parsing
        ui.warn(f"ASE parsing failed: {e}")
        ui.print("Falling back to manual parsing...")

        with open(cif_file, "r") as f:
            contents = f.readlines()

        # Initialize variables
        data = {
            "a": None,
            "b": None,
            "c": None,
            "alpha": None,
            "beta": None,
            "gamma": None,
            "spacegroup": None,
            "atomic_numbers": [],
            "symbols": [],
            "positions": [],
            "name": os.path.basename(cif_file).replace(".cif", ""),
        }

        # Cell and space-group number: the value is the word after the tag,
        # with any standard uncertainty dropped ("5.4307(2)" -> 5.4307).
        cell_tags = {
            "_cell_length_a": "a",
            "_cell_length_b": "b",
            "_cell_length_c": "c",
            "_cell_angle_alpha": "alpha",
            "_cell_angle_beta": "beta",
            "_cell_angle_gamma": "gamma",
        }
        sg_tags = ("_symmetry_Int_Tables_number", "_space_group_IT_number")
        for line in contents:
            words = line.split()
            for tag, value in zip(words, words[1:]):
                value = value.split("(")[0]
                try:
                    if tag in cell_tags:
                        data[cell_tags[tag]] = float(value)
                    elif tag in sg_tags:
                        data["spacegroup"] = int(value)
                except ValueError:
                    pass

        # Atoms: the _atom_site_ loop as written (the asymmetric unit),
        # elements from _atom_site_type_symbol, else the label.
        records = _parse_cif_atom_site_records(cif_file)
        if records is None:
            raise ValueError(f"{cif_file}: no readable _atom_site_ loop")
        symbols, positions = records
        data["atomic_numbers"] = [SYMBOL_TO_NUMBER[sym] for sym in symbols]
        data["symbols"] = symbols
        data["positions"] = positions
        data["cif_atom_symbols"] = symbols
        data["cif_atom_positions"] = positions
        data["cif_symops"] = None
        data["cif_lists_symops"] = _cif_lists_symops(cif_file)
        from mace.utils.spg import NOT_FINITE, NotFinite, check_cell, check_cellpar
        check_cell((), positions)
        cell = [data[k] for k in cell_tags.values()]
        if None in cell:                # spglib ends the process on it
            raise NotFinite(NOT_FINITE)
        check_cellpar(cell)

        return data


def _reader_notes():
    """The lines the CIF reader has for the user (the setting a file without operators was read in)."""
    from mace.utils import cif_symbols
    return cif_symbols.notes()


def _reader_refusal():
    """The reader's refusal of a CIF whose setting cannot be told: this file's error, never a reason
    to parse the file by hand."""
    from mace.utils.setting import SettingUnclear
    return SettingUnclear


def _not_finite():
    """The reader's refusal of an infinite or NaN number: also no reason to parse the file by hand."""
    from mace.utils.spg import NotFinite
    return NotFinite


def _cut_short():
    """The reader's refusal of a file with an incomplete row: by hand it would be read with the atoms left."""
    from mace.utils.cif_symbols import CutShort
    return CutShort


def select_method():
    """
    Select calculation method (HF or DFT)

    Returns:
        str: 'HF' or 'DFT'
    """
    method_options = {"1": "DFT", "2": "HF"}

    ui.print("\nSelect calculation method:")
    ui.print("1: DFT - Density Functional Theory")
    ui.print("2: HF - Hartree-Fock")

    method_choice = get_user_input("Select method", method_options, "1", listed=True)
    return method_options[method_choice]


def select_dft_functional():
    """
    Select functional/method by category

    Returns:
        tuple: (functional, basis_set_requirement) or (functional, None)
    """
    # First, select DFT category
    dft_categories = {k: v for k, v in FUNCTIONAL_CATEGORIES.items() if k != "HF"}
    category_options = {}

    for i, (key, info) in enumerate(dft_categories.items(), 1):
        category_options[str(i)] = key
        ui.print(f"\n{i}. {info['name']}")
        ui.print(f"   {info['description']}")
        # Show appropriate examples for each category
        if key == "HYBRID":
            ui.print(f"   Examples: B3LYP, PBE0, HSE06, LC-wPBE")
        elif key == "3C":
            ui.print(f"   Examples: PBEh-3C, HSE-3C, B97-3C")
        else:
            ui.print(f"   Examples: {', '.join(info['functionals'][:4])}")

    category_choice = get_user_input(
        "Select functional category", category_options, "3", listed=True
    )  # Default to HYBRID
    selected_category = category_options[category_choice]

    # Then select specific functional
    category_info = dft_categories[selected_category]
    functional_options = {
        str(i + 1): func for i, func in enumerate(category_info["functionals"])
    }
    # Enter takes the category's own default (PBE for GGA, HSE06 for the hybrids, ...)
    from .d12_constants import CATEGORY_DEFAULT
    wanted = CATEGORY_DEFAULT.get(selected_category)
    functional_default = next((k for k, f in functional_options.items() if f == wanted), "1")

    ui.print(f"\nAvailable {category_info['name']}:")
    for key, func in functional_options.items():
        # Build the description string
        desc_parts = []

        # Add functional description if available
        if "descriptions" in category_info and func in category_info["descriptions"]:
            desc_parts.append(category_info["descriptions"][func])

        # Add D3 support indicator
        if func in D3_FUNCTIONALS:
            desc_parts.append("[D3✓]")

        # Add basis requirement for 3C methods
        if selected_category == "3C" and "basis_requirements" in category_info:
            basis = category_info["basis_requirements"].get(func, "")
            desc_parts.append(f"(requires {basis})")

        if key == functional_default:
            desc_parts.append("(default)")

        # Print the functional with description
        if desc_parts:
            ui.print(f"{key}: {func} - {' '.join(desc_parts)}")
        else:
            ui.print(f"{key}: {func}")

    functional_choice = get_user_input(
        f"Select {category_info['name']}", functional_options, functional_default, listed=True
    )
    selected_functional = functional_options[functional_choice]

    # Check if functional has basis set requirement
    if selected_category == "3C" and "basis_requirements" in category_info:
        required_basis = category_info["basis_requirements"].get(selected_functional)
        return selected_functional, required_basis

    return selected_functional, None


def is_trigonal(spacegroup):
    """
    Check if space group is trigonal

    Args:
        spacegroup (int): Space group number

    Returns:
        bool: True if trigonal, False otherwise
    """
    return 143 <= spacegroup <= 167


def detect_trigonal_setting(cif_data):
    """
    Detect whether a trigonal structure is in hexagonal or rhombohedral axes

    Args:
        cif_data (dict): Parsed CIF data

    Returns:
        str: 'hexagonal_axes' or 'rhombohedral_axes'
    """
    # Check if it's a trigonal space group
    if 143 <= cif_data["spacegroup"] <= 167:
        # Determine which setting based on cell parameters
        if (
            abs(cif_data["alpha"] - 90) < 1e-3
            and abs(cif_data["beta"] - 90) < 1e-3
            and abs(cif_data["gamma"] - 120) < 1e-3
        ):
            # Alpha ~ 90, beta ~ 90, gamma ~ 120 indicates hexagonal axes
            return "hexagonal_axes"
        elif (
            abs(cif_data["alpha"] - cif_data["beta"]) < 1e-3
            and abs(cif_data["beta"] - cif_data["gamma"]) < 1e-3
        ):
            # Alpha = beta = gamma != 90 indicates rhombohedral axes
            return "rhombohedral_axes"

    # Default to hexagonal axes
    return "hexagonal_axes"


def _parse_cif_atom_site_records(cif_file):
    """Return (symbols, fractional_positions) from the raw ``_atom_site_`` loop.

    Per the CIF specification these records are the asymmetric unit — CIF
    readers (ASE) expand them with ``_symmetry_equiv_pos_as_xyz`` into the
    full cell. CRYSTAL wants the asymmetric unit alongside the space-group
    number, so the raw records are exactly the safe no-spglib fallback:
    writing the EXPANDED cell with a declared space group makes CRYSTAL
    re-apply the operators and generate clashing duplicates for any
    structure with general positions (real case: 3_dia3, Fd-3m, atoms
    0.685 A apart -> ERROR NEIGHB). Returns None if the loop can't be parsed.
    """
    try:
        with open(cif_file, "r", errors="ignore") as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines):
            if line.strip().lower() != "loop_":
                continue
            tags = []
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("_"):
                tags.append(lines[j].strip().split()[0].lower())
                j += 1
            if "_atom_site_fract_x" not in tags:
                continue
            ix = tags.index("_atom_site_fract_x")
            iy = tags.index("_atom_site_fract_y")
            iz = tags.index("_atom_site_fract_z")
            if "_atom_site_type_symbol" in tags:
                isym = tags.index("_atom_site_type_symbol")
            elif "_atom_site_label" in tags:
                isym = tags.index("_atom_site_label")
            else:
                return None
            symbols, positions = [], []
            while j < len(lines):
                row = lines[j].strip()
                if not row or row.startswith(("_", "#")) or \
                        row.lower().startswith(("loop_", "data_")):
                    break
                parts = row.split()
                if len(parts) < len(tags):
                    break
                # The first run of letters names the element (the rule of
                # mace.utils.cif_symbols): "BI1" -> Bi, "C1A" -> C, not Ca.
                alpha = re.match(r"[^A-Za-z]*([A-Za-z]*)", parts[isym]).group(1)
                sym = alpha[:2].capitalize()
                if sym not in SYMBOL_TO_NUMBER:
                    sym = alpha[:1].upper()
                if sym not in SYMBOL_TO_NUMBER:
                    return None
                symbols.append(sym)
                # strip esd parentheses, e.g. "0.1234(5)"
                positions.append([float(parts[k].split("(")[0])
                                  for k in (ix, iy, iz)])
                j += 1
            return (symbols, positions) if symbols else None
        return None
    except Exception:
        return None


def _cif_lists_symops(cif_file):
    """True when the CIF spells out its symmetry operators.

    Without such a loop ASE builds the operators from the space-group number
    alone, in origin choice 1 for the groups that have two origins.
    """
    try:
        with open(cif_file, "r", errors="ignore") as f:
            text = f.read().lower()
    except OSError:
        return False
    return ("_symmetry_equiv_pos_as_xyz" in text
            or "_space_group_symop_operation_xyz" in text
            or "_space_group_symop.operation_xyz" in text)


class AmbiguousOriginError(ValueError):
    """A CIF in a two-origin space group whose origin choice cannot be told."""


_HM_TAGS = ("_symmetry_space_group_name_h-m", "_space_group_name_h-m_alt",
            "_space_group.name_h-m_alt")


def _cif_tag_value(text, tag):
    """The value of a one-line CIF tag (quotes stripped), or None."""
    m = re.search(rf"^[ \t]*{re.escape(tag)}[ \t]+(.+?)[ \t]*$", text,
                  re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    value = m.group(1).strip()
    if len(value) >= 2 and value[0] in "'\"" and value[-1] == value[0]:
        value = value[1:-1]
    return value.strip()


def cif_origin_tag(text):
    """(origin choice, tag) the CIF text itself declares, or (None, None).

    Read from _space_group.IT_coordinate_system_code ('1' / '2'), ASE's
    _symmetry_space_group_setting, or an H-M symbol's origin suffix
    (':1' / ':2', or ICSD's 'S' / 'Z' for origin choice 1 / 2).
    """
    for tag in ("_space_group.it_coordinate_system_code",
                "_space_group_it_coordinate_system_code",
                "_symmetry_space_group_setting"):
        value = _cif_tag_value(text, tag)
        if value in ("1", "2"):
            return int(value), tag
    for tag in _HM_TAGS:
        value = _cif_tag_value(text, tag)
        if not value:
            continue
        m = re.search(r":\s*([12SZsz])$", value) or re.search(r"\s([SZsz])$", value)
        if m:
            code = m.group(1).upper()
            return {"1": 1, "S": 1, "2": 2, "Z": 2}[code], f"{tag} '{value}'"
        m = re.search(r"origin\s*(?:choice\s*)?([12])", value, re.IGNORECASE)
        if m:
            return int(m.group(1)), f"{tag} '{value}'"
    return None, None


_HALL_CACHE = {}


def _symops_origin_choice(symops, spacegroup):
    """1 or 2 when the CIF's listed operators are exactly that origin
    choice's operators of the space group (spglib's tables), else None."""
    if not SPGLIB_AVAILABLE or not symops:
        return None

    def norm(ops):
        out = set()
        for rot, trans in ops:
            t = np.round(np.mod(np.asarray(trans, float), 1.0), 4) % 1.0
            out.add((tuple(np.rint(np.asarray(rot)).astype(int).ravel()),
                     tuple(float(v) for v in t)))
        return out

    have = norm(symops)
    found = []
    try:
        if spacegroup not in _HALL_CACHE:
            _HALL_CACHE[spacegroup] = _hall_numbers(spacegroup)
        for hall, choice in _HALL_CACHE[spacegroup]:
            if choice not in ("1", "2"):
                continue
            db = spglib.get_symmetry_from_database(hall)
            if norm(zip(db["rotations"], db["translations"])) == have:
                found.append(int(choice))
    except Exception:
        return None
    return found[0] if len(found) == 1 else None


def _expand_in_origin(symbols, positions, spacegroup, cellpar, setting):
    """ASE's expansion of the CIF records in ITA origin choice SETTING."""
    import warnings
    from ase.spacegroup import crystal

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return crystal(list(symbols), [list(p) for p in positions],
                       spacegroup=spacegroup, setting=setting,
                       cellpar=list(cellpar), onduplicates="keep")


def _structure_fingerprint(atoms, cutoff=5.0):
    """A translation-invariant summary: per atom, its element and sorted
    neighbor distances. Two origin readings that build the same structure,
    only shifted, give the same fingerprint."""
    from ase.neighborlist import neighbor_list

    i, d = neighbor_list("id", atoms, cutoff)
    per = [[] for _ in range(len(atoms))]
    for a, dist in zip(i, d):
        per[a].append(round(float(dist), 2))
    return sorted((int(z), tuple(sorted(p)[:24])) for z, p in zip(atoms.numbers, per))


def _origin_from_expansion(symbols, positions, spacegroup, cellpar):
    """(choice, note) from expanding the records in both origin choices.

    A reading is valid when its atoms do not overlap (no pair under 0.5 A)
    and spglib finds the CIF's own space group in it. One valid reading is
    taken. Two valid readings that build the same structure (only shifted)
    take origin choice 2, CRYSTAL's default; two that build different
    structures take the one with fewer atoms (the other turns special
    positions into general ones, as diamond at (1/8, 1/8, 1/8) does in
    origin choice 1), and two of the same size cannot be told apart:
    AmbiguousOriginError.
    """
    from ase.neighborlist import neighbor_list

    readings = {}
    for setting in (1, 2):
        try:
            atoms = _expand_in_origin(symbols, positions, spacegroup, cellpar, setting)
        except Exception:
            continue
        overlap = len(neighbor_list("i", atoms, 0.5)) > 0
        group = None
        if SPGLIB_AVAILABLE:
            try:
                ds = attribute_dataset(spglib.get_symmetry_dataset(
                    (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
                    symprec=1e-2))
                group = ds.number if ds is not None else None
            except Exception:
                group = None
        valid = not overlap and (group is None or group == spacegroup)
        readings[setting] = dict(atoms=atoms, n=len(atoms), valid=valid,
                                 overlap=overlap, group=group)
    if not readings:
        return None, None
    valid = [s for s in (1, 2) if s in readings and readings[s]["valid"]]
    if len(valid) == 1:
        s = valid[0]
        other = readings.get(3 - s)
        why = ""
        if other is not None:
            why = (f"; origin choice {3 - s} would build "
                   f"{other['n']} atoms"
                   + (" with overlapping atoms" if other["overlap"] else "")
                   + (f" in space group {other['group']}"
                      if other["group"] not in (None, spacegroup) else ""))
        return s, f"the atom positions{why}"
    pool = valid or [s for s in (1, 2) if s in readings]
    if len(pool) == 1:
        return pool[0], "the only origin choice ASE could expand"
    r1, r2 = readings[1], readings[2]
    if r1["n"] != r2["n"]:
        s = 1 if r1["n"] < r2["n"] else 2
        return s, (f"the atom positions: origin choice {s} builds "
                   f"{readings[s]['n']} atoms, origin choice {3 - s} "
                   f"{readings[3 - s]['n']}")
    if _structure_fingerprint(r1["atoms"]) == _structure_fingerprint(r2["atoms"]):
        return 2, "both origin choices build the same structure"
    if not valid:
        return 2, "neither origin choice reproduces the space group; CRYSTAL's default taken"
    raise AmbiguousOriginError(
        f"space group {spacegroup} has two origin choices and this CIF's atoms "
        f"fit both (two different {r1['n']}-atom structures). Say which one "
        f"the coordinates use: add `_space_group.IT_coordinate_system_code '1'` "
        f"(or '2') to the CIF, or set origin_setting ALTERNATE (origin choice 1) "
        f"or STANDARD (origin choice 2)."
    )


def resolve_cif_origin(cif_file, spacegroup, records, cellpar, symops, lists_symops):
    """(choice, source) for a CIF in a space group with two origins.

    The CIF's listed operators decide when they match one choice; then its
    origin tags; then the atoms themselves (_origin_from_expansion). None
    for a group with one origin. Raises AmbiguousOriginError.
    """
    if spacegroup not in MULTI_ORIGIN_SPACEGROUPS:
        return None, None
    try:
        with open(cif_file, "r", errors="ignore") as f:
            text = f.read()
    except OSError:
        text = ""
    tag_choice, tag = cif_origin_tag(text)
    if lists_symops:
        op_choice = _symops_origin_choice(symops, spacegroup)
        if op_choice is not None:
            if tag_choice is not None and tag_choice != op_choice:
                ui.warn(f"Warning: {os.path.basename(str(cif_file))}: {tag} says origin "
                        f"choice {tag_choice} but its symmetry operators are origin "
                        f"choice {op_choice}; following the operators.")
            return op_choice, "the CIF's symmetry operators"
        if tag_choice is not None:
            return tag_choice, tag
        return None, None
    if tag_choice is not None:
        return tag_choice, tag
    if not records:
        return None, None
    return _origin_from_expansion(records[0], records[1], spacegroup, cellpar)


def apply_origin_setting(cif_data, options):
    """cif_data expanded in the origin choice the deck will declare.

    origin_setting STANDARD (origin choice 2) or ALTERNATE (origin choice 1)
    states which origin the CIF's coordinates use and overrides what was read
    from the CIF; AUTO keeps the choice parse_cif read. A CIF that lists its
    operators is already expanded by them and is left as it is.
    """
    spacegroup = cif_data.get("spacegroup")
    if spacegroup not in MULTI_ORIGIN_SPACEGROUPS:
        return cif_data
    setting = (options or {}).get("origin_setting", "AUTO")
    wanted = {"STANDARD": 2, "ALTERNATE": 1}.get(setting)
    if wanted is None or wanted == cif_data.get("cif_origin_choice"):
        return cif_data
    have = cif_data.get("cif_origin_choice")
    if have is not None:
        ui.warn(f"Warning: origin_setting {setting} (origin choice {wanted}) overrides "
                f"origin choice {have} read from {cif_data.get('cif_origin_source')}.")
    out = dict(cif_data)
    out["cif_origin_choice"] = wanted
    out["cif_origin_source"] = f"origin_setting {setting}"
    raw_syms = cif_data.get("cif_atom_symbols")
    raw_pos = cif_data.get("cif_atom_positions")
    if cif_data.get("cif_lists_symops", True) or not raw_syms or not raw_pos:
        return out
    atoms = _expand_in_origin(raw_syms, raw_pos, spacegroup,
                              [cif_data[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")],
                              wanted)
    out["symbols"] = atoms.get_chemical_symbols()
    out["atomic_numbers"] = [SYMBOL_TO_NUMBER[s] for s in out["symbols"]]
    out["positions"] = atoms.get_scaled_positions()
    return out


def deck_origin_choice(spacegroup, positions, origin_setting="AUTO", cif_origin=None):
    """The ITA origin choice (1 or 2) a deck for these atoms declares.

    Only the space groups with two origins have a choice; None otherwise.
    CRYSTAL's IFSO = 0 ("0 0 0") takes origin choice 2 and IFSO = 1 ("0 0 1")
    origin choice 1 (manual p. 19-20, and the two diamond decks on p. 373).
    origin_setting STANDARD / ALTERNATE force choice 2 / 1. With AUTO, the
    choice read from the CIF (cif_origin, see resolve_cif_origin) is taken;
    without one, Fd-3m atoms at (0, 0, 0) but none at (1/8, 1/8, 1/8) are
    read as origin choice 1, and everything else as 2.
    """
    if spacegroup not in MULTI_ORIGIN_SPACEGROUPS:
        return None
    spg_info = MULTI_ORIGIN_SPACEGROUPS[spacegroup]
    if origin_setting == "ALTERNATE" and "alt_crystal_code" in spg_info:
        return 1
    if origin_setting == "STANDARD":
        return 2
    if cif_origin in (1, 2):
        return cif_origin
    if origin_setting == "AUTO" and spacegroup == 227:
        std_pos = spg_info.get("default_pos", (0.125, 0.125, 0.125))
        alt_pos = spg_info.get("alt_pos", (0.0, 0.0, 0.0))
        std_detected = any(
            all(abs(pos[k] - std_pos[k]) < 0.01 for k in range(3)) for pos in positions
        )
        alt_detected = any(
            all(abs(pos[k] - alt_pos[k]) < 0.01 for k in range(3)) for pos in positions
        )
        if alt_detected and not std_detected:
            return 1
    return 2


def expand_to_p1(cif_data, options):
    """cif_data with every atom of the cell the symmetrized deck describes.

    ASE expands the CIF's atom records with the CIF's own operators when it
    lists them, and otherwise with origin choice 1 of the space group. For a
    group with two origins parse_cif already re-expanded the records in the
    origin the CIF uses (resolve_cif_origin): diamond at (1/8, 1/8, 1/8)
    read in origin choice 1 is 16 atoms at Fd-3m 16c instead of diamond's 8,
    and FeSe P4/nmm in origin choice 2 read as choice 1 is 12 atoms instead
    of 4. Here only an explicit origin_setting (STANDARD / ALTERNATE) can
    still change the origin (apply_origin_setting).
    """
    return apply_origin_setting(cif_data, options)


def _hall_numbers(number):
    """spglib's Hall numbers for one space-group type, first (default) first."""
    halls = []
    for hall in range(1, 531):
        sgtype = attribute_dataset(spglib.get_spacegroup_type(hall))
        if sgtype.number == number:
            halls.append((hall, str(sgtype.choice)))
    return halls


def reduce_in_spglib_setting(cif_data, cell, tolerance, number):
    """cif_data as spglib's space group NUMBER in spglib's standard setting.

    Declaring spglib's group while keeping the CIF's cell and atoms makes
    CRYSTAL apply that group's standard operators to a cell in another
    setting (a primitive rhombohedral cell of rock salt written as Fm-3m
    becomes a quarter-volume cube). The standardized conventional cell,
    its asymmetric unit and its lattice parameters are taken instead.

    For a group with two origins the origin is the one the deck will
    declare (deck_origin_choice): choice 2, or for Fd-3m whichever
    choice its atoms are then read as.
    """
    halls = _hall_numbers(number)
    candidates = [halls[0][0]]
    if number in MULTI_ORIGIN_SPACEGROUPS:
        by_choice = {choice: hall for hall, choice in halls}
        candidates = [by_choice["2"], by_choice["1"]]

    chosen = None
    chosen_origin = None
    for origin, hall in zip((2, 1), candidates):
        dataset = attribute_dataset(
            spglib.get_symmetry_dataset(cell, symprec=tolerance, hall_number=hall)
        )
        std = (dataset.std_lattice, dataset.std_positions, dataset.std_types)
        std_dataset = attribute_dataset(
            spglib.get_symmetry_dataset(std, symprec=tolerance, hall_number=hall)
        )
        unique = sorted(set(int(i) for i in std_dataset.equivalent_atoms))
        positions = [[float(v) % 1.0 for v in std[1][i]] for i in unique]
        numbers = [int(std[2][i]) for i in unique]
        if chosen is None:
            chosen = (std[0], positions, numbers)
            chosen_origin = origin if len(candidates) > 1 else None
        if len(candidates) == 1 or deck_origin_choice(number, positions) == origin:
            chosen = (std[0], positions, numbers)
            chosen_origin = origin if len(candidates) > 1 else None
            break

    lattice, positions, numbers = chosen
    lattice = np.asarray(lattice)
    lengths = np.linalg.norm(lattice, axis=1)

    def angle(u, v):
        cos = np.dot(lattice[u], lattice[v]) / (lengths[u] * lengths[v])
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    reduced = dict(cif_data)
    reduced.update(
        a=float(lengths[0]), b=float(lengths[1]), c=float(lengths[2]),
        alpha=angle(1, 2), beta=angle(0, 2), gamma=angle(0, 1),
        spacegroup=number,
        cif_origin_choice=chosen_origin,
        cif_origin_source="spglib's standard cell" if chosen_origin else None,
        atomic_numbers=numbers,
        symbols=[ATOMIC_NUMBER_TO_SYMBOL[z] for z in numbers],
        positions=positions,
    )
    ui.print(
        f"Writing spglib's standard cell for space group {number}: "
        f"a={reduced['a']:.6f} b={reduced['b']:.6f} c={reduced['c']:.6f} "
        f"alpha={reduced['alpha']:.4f} beta={reduced['beta']:.4f} "
        f"gamma={reduced['gamma']:.4f}, {len(numbers)} unique atoms"
    )
    return reduced


def _keep_cif_space_group(cif_data):
    """cif_data for a deck that keeps the CIF's own space group unreduced.

    The CIF's _atom_site_ records are its asymmetric unit, in its own
    setting: what CRYSTAL expands under the declared group (R-3c Ag2Br3,
    whose 6-decimal coordinates spglib reads as a lower group: 2 records,
    30 atoms built). The expanded cell ASE builds is the whole cell; written
    under the group it made every atom a copy CRYSTAL had to fold back onto
    the original, which only works while the copies land within CRYSTAL's
    tolerance, and the GUI's d12 reader (ase) refused such a deck outright.
    So the records are used when there are fewer of them; otherwise the
    atoms are kept as they are.
    """
    refusal = _kept_group_refusal(cif_data)
    if refusal:
        cif_data = dict(cif_data, setting_refusal=refusal)
    raw_syms = cif_data.get("cif_atom_symbols")
    raw_pos = cif_data.get("cif_atom_positions")
    if not raw_syms or not raw_pos or len(raw_syms) >= len(cif_data.get("symbols", [])):
        return cif_data
    kept = dict(cif_data)
    kept["symbols"] = list(raw_syms)
    kept["atomic_numbers"] = [SYMBOL_TO_NUMBER[s] for s in raw_syms]
    kept["positions"] = [[p % 1.0 for p in pos] for pos in raw_pos]
    return kept


class SettingRefused(ValueError):
    """A deck that would not describe the CIF's structure in the setting CRYSTAL reads from the number."""


NONSTANDARD_SETTINGS = ("STANDARDIZE", "REFUSE")
SETTING_NOTICE = ("Setting: this CIF is {own}; CRYSTAL reads No. {number} as {deck}. Deck written in {deck}: "
                  "{change}. Miller indices, k-point labels and tensor axes follow the new cell.")
SETTING_LARGER = ("The cell is {times} times the conventional cell of {symbol} (No. {number}); "
                  "kept as given, {n} unique atoms.")
SETTING_TRANSFORM = "Build › Transform Cell…, or `mace build run cell.standardize`"
SETTING_REFUSE = ("this CIF is {own}; CRYSTAL reads No. {number} as {deck}, and nonstandard_setting is REFUSE: "
                  "transform it first (" + SETTING_TRANSFORM + "), or set nonstandard_setting to STANDARDIZE")
SETTING_ATOM_KEYED = ("{what} are numbered on the deck's atoms, and this CIF must be rewritten in the standard "
                      "setting first: transform it (" + SETTING_TRANSFORM + "), then set them")
SETTING_LARGER_MOVED = ("this cell is {times} times the conventional cell and in a non-standard setting; "
                        "transform it first or write P1")
SETTING_NO_MOVE = ("this CIF is not in the setting CRYSTAL reads No. {number} in ({deck}) and MACE found no "
                   "volume-keeping change of cell into it; transform it first or write P1")
SETTING_NO_PROOF = ("the deck's atoms do not expand to this CIF's structure under {deck} (No. {number}); "
                    "write P1")
SETTING_LARGER_REFUSED = "this cell is {times} times the conventional cell: write P1"
SETTING_KEPT_GROUP = ("this CIF's symmetry operators are not those of {deck}, the setting CRYSTAL reads "
                      "No. {number} in, and its atoms have another group at this tolerance, so the deck would "
                      "not be its structure: raise `symmetry_tolerance`, or write P1")
SETTING_SUMMARY = "{n} of {total} CIFs were written in the standard setting: {names}"
_ATOM_KEYED = (("fixed_atoms", "fixed atoms"), ("site_states", "site states"))


def _cell_rows(cif_data):
    from ase.geometry import cellpar_to_cell
    return np.array(cellpar_to_cell([float(cif_data[k]) for k in ("a", "b", "c", "alpha", "beta", "gamma")]))


def _deck_axes_rhombohedral(cif_data, options):
    """True when the deck declares rhombohedral axes (IFHR 1), as create_d12_file decides it."""
    if not is_trigonal(cif_data["spacegroup"]):
        return False
    axes = (options or {}).get("trigonal_axes", "AUTO")
    if axes == "RHOMBOHEDRAL_AXES":
        return True
    return axes == "AUTO" and detect_trigonal_setting(cif_data) == "rhombohedral_axes"


def _deck_hall(cif_data, options, origin=None):
    """The Hall entry the deck of this cif_data declares: its number with the origin choice and the
    axes create_d12_file writes."""
    from mace.utils import setting
    number = cif_data["spacegroup"]
    if origin is None and number in MULTI_ORIGIN_SPACEGROUPS:
        origin = deck_origin_choice(number, cif_data["positions"],
                                    (options or {}).get("origin_setting", "AUTO"),
                                    cif_data.get("cif_origin_choice"))
    return setting.deck_hall(number, origin, _deck_axes_rhombohedral(cif_data, options))


def _kept_group_refusal(cif_data):
    """The refusal for a deck that keeps the CIF's own group and records although spglib finds
    another group, when the declared setting's operators are neither among the operators the CIF is
    expanded by nor operators of the cell itself (a cell of higher symmetry than its CIF names has
    them, and CRYSTAL folds the copies back: such a deck was always the CIF's structure); None when the
    deck is the structure, when there is nothing to compare, or without spglib."""
    number = cif_data.get("spacegroup")
    ops = cif_data.get("cif_symops")
    if not SPGLIB_AVAILABLE or not ops or not number or number <= 1:
        return None
    if number in MULTI_ORIGIN_SPACEGROUPS and not cif_data.get("cif_lists_symops"):
        return None                       # ase expanded by origin choice 1; the origin logic re-expands
    from mace.utils import setting
    deck = _deck_hall(cif_data, None)
    deck_ops = setting.operators(deck)
    if setting.has_operators(ops, deck_ops, 0.0, 1.0):
        return None
    lattice = _cell_rows(cif_data)
    edge = float(np.linalg.norm(lattice, axis=1).min())
    cell = (lattice, np.array(cif_data["positions"], dtype=float), list(cif_data["atomic_numbers"]))
    for tol in (1e-5, 1e-3):
        try:
            ds = attribute_dataset(spglib.get_symmetry_dataset(cell, symprec=tol))
        except setting.spglib_errors():     # no group found: None from spglib up to 2.6, raised by later ones
            ds = None
        if ds is not None and setting.has_operators(list(zip(ds.rotations, ds.translations)), deck_ops,
                                                    tol, edge):
            return None
    return SETTING_KEPT_GROUP.format(deck=setting.type_symbol(number), number=number)


def _record_atoms(cif_data, positions, tol):
    """For each CIF record, the index of the cell's atom on it (the first of its element within tol),
    in the records' order; a record on no atom is left out."""
    raw_syms = cif_data.get("cif_atom_symbols") or []
    raw_pos = cif_data.get("cif_atom_positions") or []
    found = []
    symbols = cif_data["symbols"]
    for sym, pos in zip(raw_syms, raw_pos):
        for i, (s2, p2) in enumerate(zip(symbols, positions)):
            if s2 == sym and i not in found and \
                    all(abs((float(a) - float(b) + 0.5) % 1.0 - 0.5) < tol for a, b in zip(pos, p2)):
                found.append(i)
                break
    return found


def _symbol_from_file(cif_file):
    try:
        with open(cif_file, "r", errors="ignore") as f:
            text = f.read()
    except OSError:
        return None
    for tag in _HM_TAGS:
        value = _cif_tag_value(text, tag)
        if value:
            return value
    return None


def deck_setting_step(cif_data, options, cif_file=None, own_cif=False):
    """cif_data in the setting a 3D deck's (number, IFHR, IFSO) means to CRYSTAL.

    CRYSTAL reads a space-group number as the group's standard setting (manual p. 24, note 11: "if
    the group is identified by its number (3-74), the conventional setting for the unique axis is
    adopted"; measured for the cell choice, the obverse R setting and the origin too). A cell already
    in it comes back as it is. A cell in another setting, with another origin or on other axes is
    moved into it rigidly (mace.utils.setting.carry: every atom and every CIF record keeps its place
    in the lists, nothing is idealized), with the notice. A cell larger than the conventional one (a
    supercell, a centered cell written in the primitive group) is kept as given, with its unit marked
    for the reduction: one atom per orbit of the deck's operators, the CIF's records first.
    SettingRefused when a move is needed but refused by ``nonstandard_setting`` REFUSE, by options
    numbered on the deck's atoms or by the starting-spin route (``own_cif``), and when the proof fails
    (the deck's atoms, expanded by the declared operators, must be the cell's atoms).

    Decks other than CRYSTAL, group 1 and P1 handling come back unchanged; so does a cell whose group
    spglib reads differently (the mismatch path keeps its own rules) or cannot read."""
    options = options or {}
    number = cif_data.get("spacegroup")
    if str(options.get("dimensionality", "CRYSTAL")).upper() != "CRYSTAL" or not number or number <= 1 \
            or options.get("symmetry_handling") == "P1":
        return cif_data
    if not SPGLIB_AVAILABLE:
        symbol = _symbol_from_file(cif_file) if cif_file else None
        from ase.spacegroup import Spacegroup
        from ase.spacegroup.spacegroup import SpacegroupError
        from mace.utils.setting import NOT_CHECKED
        try:
            squeeze = lambda t: "".join(str(t).split()).replace("_", "").lower()   # noqa: E731
            if symbol and squeeze(symbol) != squeeze(Spacegroup(number).symbol):
                ui.warn(f"{symbol}: {NOT_CHECKED}")
        except SpacegroupError:             # a number ase's table does not hold: no symbol to compare with
            pass
        return cif_data
    from mace.utils import setting
    tol = float(options.get("symmetry_tolerance", 1e-5))
    try:
        lattice = _cell_rows(cif_data)
        positions = np.array(cif_data["positions"], dtype=float).reshape(-1, 3)
        numbers = [int(z) for z in cif_data["atomic_numbers"]]
        deck = _deck_hall(cif_data, options)
        found = setting.setting_of(lattice, positions, numbers, tol, deck=deck)
        if found is not None and found.kind not in ("standard", "larger_cell") \
                and number in MULTI_ORIGIN_SPACEGROUPS and options.get("origin_setting", "AUTO") != "ALTERNATE":
            # a moved cell declares CRYSTAL's default origin (choice 2)
            deck = _deck_hall(cif_data, options, origin=2)
            found = setting.setting_of(lattice, positions, numbers, tol, deck=deck)
    except setting.spglib_errors() as e:    # a cell spglib does not take, or (2.7 and later) finds no group for
        ui.warn(f"The setting of this CIF was not checked ({e}).")
        return cif_data
    if found is None or found.kind == "standard":
        return cif_data
    edge = float(np.linalg.norm(lattice, axis=1).min())
    frac_tol = max(1e-4, tol / edge)
    deck_ops = setting.operators(deck)
    facts = dict(number=number, deck=found.deck_symbol, times=found.times)
    if found.kind == "larger_cell":
        first = _record_atoms(cif_data, positions, frac_tol)
        unit = setting.unit_by_operators(positions, numbers, deck_ops, tol, edge, first=first)
        if not setting.expansion_matches(lattice, positions[unit], [numbers[i] for i in unit], deck_ops,
                                         positions, numbers, tol):
            raise SettingRefused(SETTING_NO_PROOF.format(**facts))
        ui.print(SETTING_LARGER.format(symbol=found.deck_symbol, n=len(unit), **facts))
        return dict(cif_data, deck_unit=unit)
    own = {"setting": f"in {found.symbol}", "origin": f"in {found.deck_symbol} with another origin",
           "axes": f"in {found.deck_symbol} on other axes"}[found.kind]
    wanted = str(options.get("nonstandard_setting") or "STANDARDIZE").upper()
    if wanted not in NONSTANDARD_SETTINGS:
        raise SettingRefused(f"nonstandard_setting must be one of {', '.join(NONSTANDARD_SETTINGS)} "
                             f"(got {options.get('nonstandard_setting')!r})")
    if wanted == "REFUSE":
        raise SettingRefused(SETTING_REFUSE.format(own=own, **facts))
    for key, what in _ATOM_KEYED:
        if options.get(key) or (options.get("optimization_settings") or {}).get(key):
            raise SettingRefused(SETTING_ATOM_KEYED.format(what=what[:1].upper() + what[1:]))
    if own_cif:          # the starting-spin route writes its own cell (handoff_in.spin_cell): never moved here
        raise SettingRefused(SETTING_ATOM_KEYED.format(what="Starting spins"))
    if found.times > 1:
        raise SettingRefused(SETTING_LARGER_MOVED.format(**facts))
    try:
        if found.times != 1:
            raise ValueError("no move")
        new_lattice, moved = setting.carry(lattice, positions, found.matrix, found.shift)
    except ValueError:
        raise SettingRefused(SETTING_NO_MOVE.format(**facts))
    moved = moved % 1.0
    out = dict(cif_data)
    out["positions"] = [[float(v) for v in p] for p in moved]
    lengths = np.linalg.norm(new_lattice, axis=1)

    def angle(u, v):
        cos = float(new_lattice[u] @ new_lattice[v] / (lengths[u] * lengths[v]))
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    out.update(a=float(lengths[0]), b=float(lengths[1]), c=float(lengths[2]),
               alpha=angle(1, 2), beta=angle(0, 2), gamma=angle(0, 1))
    if cif_data.get("cif_atom_positions"):
        out["cif_atom_positions"] = [[float(v) for v in p] for p in
                                     setting.carry(lattice, cif_data["cif_atom_positions"],
                                                   found.matrix, found.shift)[1] % 1.0]
    if cif_data.get("cif_symops"):
        out["cif_symops"] = [(r.tolist(), [float(v) for v in t])
                             for r, t in setting._moved_ops(cif_data["cif_symops"], found.matrix, found.shift)]
    out.pop("spglib_origin_shift", None)
    if number in MULTI_ORIGIN_SPACEGROUPS:
        choice = 1 if options.get("origin_setting", "AUTO") == "ALTERNATE" else 2
        out["cif_origin_choice"], out["cif_origin_source"] = choice, "the standard setting"
    first = _record_atoms(out, moved, frac_tol)
    unit = setting.unit_by_operators(moved, numbers, deck_ops, tol, edge, first=first)
    if not setting.expansion_matches(new_lattice, moved[unit], [numbers[i] for i in unit], deck_ops,
                                     moved, numbers, tol):
        raise SettingRefused(SETTING_NO_PROOF.format(**facts))
    out["deck_unit"] = unit
    out["setting_notice"] = SETTING_NOTICE.format(own=own, change=setting.change_text(found.matrix, found.shift),
                                                  **facts)
    ui.print(out["setting_notice"])
    return out


def verify_and_reduce_to_asymmetric_unit(
    cif_data, tolerance=1e-5, validate_symmetry=False, interactive=None, own_cif=False, point_group=None,
):
    """
    Verify spglib symmetry analysis matches CIF data and reduce to asymmetric unit

    Args:
        cif_data (dict): Parsed CIF data
        tolerance (float): Symmetry tolerance for spglib
        validate_symmetry (bool): Whether to validate that symmetry operations can reconstruct the original structure
        interactive (bool, optional): may the user be asked (default: only
            when stdin is a terminal). When not, every question takes the
            prompt's own default.
        own_cif (bool): the CIF is the one the starting-spin route wrote in
            the group its spins keep: a space group mismatch is expected, so
            the CIF's group is kept with no warning and no question.
        point_group (int, optional): the point group above 1 a MOLECULE deck
            of this cell is written in (molecule_deck_group): the space group
            does not describe that deck, so a mismatch and an asymmetric unit
            of every atom are said in one line (POINT_NOT_SPACE), with no
            warning and no question.

    Returns:
        dict: Modified CIF data with only asymmetric unit atoms, or original if verification fails
    """
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not SPGLIB_AVAILABLE:
        raw_syms = cif_data.get("cif_atom_symbols")
        raw_pos = cif_data.get("cif_atom_positions")
        if raw_syms and len(raw_syms) < len(cif_data.get("symbols", [])):
            ui.warn(
                "Warning: spglib not available - using the CIF's own atom "
                "records as the asymmetric unit."
            )
            reduced = dict(cif_data)
            reduced["symbols"] = list(raw_syms)
            reduced["atomic_numbers"] = [SYMBOL_TO_NUMBER[s] for s in raw_syms]
            reduced["positions"] = [[p % 1.0 for p in pos] for pos in raw_pos]
            return reduced
        ui.warn("Warning: spglib not available, cannot reduce to asymmetric unit.")
        ui.print("Using all atoms from the CIF file.")
        return cif_data

    try:
        # Create proper lattice matrix from CIF parameters
        a, b, c = cif_data["a"], cif_data["b"], cif_data["c"]
        alpha, beta, gamma = cif_data["alpha"], cif_data["beta"], cif_data["gamma"]

        # Convert to radians
        alpha_rad = np.radians(alpha)
        beta_rad = np.radians(beta)
        gamma_rad = np.radians(gamma)

        # Build proper lattice matrix
        lattice = np.zeros((3, 3))
        lattice[0, 0] = a
        lattice[1, 0] = b * np.cos(gamma_rad)
        lattice[1, 1] = b * np.sin(gamma_rad)
        lattice[2, 0] = c * np.cos(beta_rad)
        lattice[2, 1] = (
            c
            * (np.cos(alpha_rad) - np.cos(beta_rad) * np.cos(gamma_rad))
            / np.sin(gamma_rad)
        )
        lattice[2, 2] = (
            c
            * np.sqrt(
                1
                - np.cos(alpha_rad) ** 2
                - np.cos(beta_rad) ** 2
                - np.cos(gamma_rad) ** 2
                + 2 * np.cos(alpha_rad) * np.cos(beta_rad) * np.cos(gamma_rad)
            )
            / np.sin(gamma_rad)
        )

        positions = np.array(cif_data["positions"])
        numbers = np.array(cif_data["atomic_numbers"])

        cell = (lattice, positions, numbers)

        # Get spacegroup data with the specified tolerance
        spacegroup_info = spglib.get_spacegroup(cell, symprec=tolerance)
        dataset = attribute_dataset(spglib.get_symmetry_dataset(cell, symprec=tolerance))

        if dataset is None:
            ui.warn("Warning: spglib could not analyze the structure symmetry.")
            ui.print("Using all atoms from the CIF file.")
            return cif_data

        detected_spacegroup_num = dataset.number
        original_spacegroup_num = cif_data["spacegroup"]

        # Stash spglib's shift from THIS cell's origin to the ITA standard one,
        # while the full atom set is still in hand - after the reduction below
        # only the asymmetric unit survives, and spglib run on that alone would
        # report a different (lower) symmetry and a meaningless shift.
        # A SLAB deck needs it: the layer group's rotation axis has to sit on
        # the in-plane origin CRYSTAL assumes. Recorded on cif_data itself so
        # every return path below carries it, including the early ones.
        cif_data["spglib_origin_shift"] = [float(v) for v in dataset.origin_shift]

        ui.print(f"\nSymmetry Analysis Results:")
        ui.print(f"  CIF space group: {original_spacegroup_num}")
        ui.print(f"  spglib detected: {detected_spacegroup_num} ({spacegroup_info})")

        # Check if space groups match
        spacegroup_match = detected_spacegroup_num == original_spacegroup_num

        if not spacegroup_match and own_cif:
            return _keep_cif_space_group(cif_data)
        if not spacegroup_match and point_group:
            # the unattended choice below, unasked: the deck is the molecule in its point group either way
            ui.print(_point_not_space(point_group, original_spacegroup_num))
            return _keep_cif_space_group(cif_data)
        if not spacegroup_match:
            ui.warn(f"⚠️  WARNING: Space group mismatch!")
            ui.print(f"     CIF file specifies space group {original_spacegroup_num}")
            ui.print(f"     spglib detects space group {detected_spacegroup_num}")
            ui.print(f"     Current tolerance: {tolerance}")
            ui.print(f"     This could indicate:")
            ui.print(f"       - Tolerance issues (try different tolerance)")
            ui.print(f"       - Incorrect CIF space group assignment")
            ui.print(f"       - Non-standard atomic positions in CIF")

            # Offer options to the user
            ui.print(f"\nOptions:")
            ui.print(f"  1: Try different tolerance values")
            ui.print(f"  2: Proceed with spglib space group {detected_spacegroup_num}")
            ui.print(
                f"  3: Use original CIF space group {original_spacegroup_num} (the CIF's own atom records)"
            )

            # Unattended runs cannot answer this. Take the documented default
            # (keep the CIF's own space group) explicitly and say so, rather
            # than letting the prompt raise EOFError and surface as a scary
            # "Error during symmetry analysis" from the outer handler. The
            # outcome is the same; the difference is that a batch of hundreds
            # now leaves an auditable record of which structures disagreed.
            # Not offered as an options-file answer: taking spglib's group
            # rewrites the cell in spglib's standard setting
            # (reduce_in_spglib_setting), which a batch should not do
            # unasked.
            if not interactive:
                ui.warn(
                    f"Space group mismatch (CIF {original_spacegroup_num} vs "
                    f"spglib {detected_spacegroup_num}) - keeping the CIF "
                    f"space group and writing the CIF's own atom records."
                )
                return _keep_cif_space_group(cif_data)

            choice = get_user_input(
                "Select option", {"1": "tolerance", "2": "spglib", "3": "original"}, "3",
                listed=True,
            )

            if choice == "1":
                # Try different tolerances
                for test_tolerance in [1e-3, 1e-4, 1e-6, 1e-7]:
                    if test_tolerance != tolerance:
                        ui.print(f"\nTrying tolerance {test_tolerance}...")
                        test_dataset = attribute_dataset(spglib.get_symmetry_dataset(
                            cell, symprec=test_tolerance
                        ))
                        if (
                            test_dataset
                            and test_dataset.number == original_spacegroup_num
                        ):
                            ui.ok(f"Match found with tolerance {test_tolerance}!")
                            use_tolerance = yes_no_prompt(
                                f"Use tolerance {test_tolerance}?", "yes"
                            )
                            if use_tolerance:
                                return verify_and_reduce_to_asymmetric_unit(
                                    cif_data, test_tolerance,
                                    interactive=interactive,
                                )

                ui.print("\nNo tolerance found that matches CIF space group.")
                final_choice = get_user_input(
                    "Final choice", {"1": "spglib", "2": "original"}, "2"
                )
                if final_choice == "2":
                    ui.print("Keeping the CIF space group and the CIF's own atom records.")
                    return _keep_cif_space_group(cif_data)
                else:
                    ui.print(
                        f"Proceeding with spglib space group {detected_spacegroup_num}"
                    )
                    return reduce_in_spglib_setting(
                        cif_data, cell, tolerance, detected_spacegroup_num
                    )

            elif choice == "2":
                ui.print(f"Proceeding with spglib space group {detected_spacegroup_num}")
                return reduce_in_spglib_setting(
                    cif_data, cell, tolerance, detected_spacegroup_num
                )
            else:
                ui.print("Keeping the CIF space group and the CIF's own atom records.")
                return _keep_cif_space_group(cif_data)
        else:
            ui.ok(f"Space group verification successful!")

        # Get unique atoms (asymmetric unit)
        equivalent_atoms = dataset.equivalent_atoms
        unique_indices = []
        seen_representatives = set()

        for i, representative in enumerate(equivalent_atoms):
            if representative not in seen_representatives:
                unique_indices.append(i)
                seen_representatives.add(representative)
        if cif_data.get("deck_unit") is not None:
            # deck_setting_step's unit (a moved cell, a cell larger than the conventional one): one atom per
            # orbit of the operators the deck declares, the CIF's own records first
            unique_indices = [int(i) for i in cif_data["deck_unit"]]

        # Verify atom count makes sense
        original_atom_count = len(numbers)
        unique_atom_count = len(unique_indices)
        symmetry_operations = len(dataset.rotations)

        ui.print(f"\nAsymmetric Unit Analysis:")
        ui.print(f"  Original atoms: {original_atom_count}")
        ui.print(f"  Unique atoms: {unique_atom_count}")
        ui.print(f"  Symmetry operations: {symmetry_operations}")
        ui.print(f"  Expected multiplicity: {original_atom_count / unique_atom_count:.1f}")

        # Check if the reduction makes sense
        if unique_atom_count >= original_atom_count and point_group:
            ui.print(_point_not_space(point_group, original_spacegroup_num))     # the prompt's default, unasked
        # Every atom its own orbit (a P1 molecule, a cell without symmetry-equivalent atoms): the "reduced"
        # set is the full set, so nothing is asked (1.1.6 warned and asked "Use the 'reduced' structure anyway?")

        # Create new cif_data with only asymmetric unit atoms
        new_cif_data = cif_data.copy()
        new_cif_data["atomic_numbers"] = [numbers[i] for i in unique_indices]
        new_cif_data["symbols"] = [cif_data["symbols"][i] for i in unique_indices]
        new_cif_data["positions"] = [positions[i] for i in unique_indices]

        # Verify the positions are reasonable and show mapping
        ui.print(f"\nAsymmetric unit atoms (with original indices):")
        for i, idx in enumerate(unique_indices):
            symbol = cif_data["symbols"][idx]
            pos = positions[idx]
            equiv_count = sum(
                1 for eq in equivalent_atoms if eq == equivalent_atoms[idx]
            )
            print(
                f"  {i + 1}: {symbol} at ({pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}) [orig #{idx + 1}, {equiv_count} equivalent]"
            )

        # Optional: Validate that symmetry operations can reconstruct original structure
        if validate_symmetry:
            ui.print("\nPerforming symmetry validation...")
            try:
                # Apply symmetry operations to asymmetric unit
                rotations = dataset.rotations
                translations = dataset.translations

                reconstructed_positions = []
                reconstructed_numbers = []

                for i, asym_idx in enumerate(unique_indices):
                    asym_pos = positions[asym_idx]
                    asym_num = numbers[asym_idx]

                    for rot, trans in zip(rotations, translations):
                        new_pos = np.dot(rot, asym_pos) + trans
                        # Wrap to unit cell
                        new_pos = new_pos % 1.0
                        reconstructed_positions.append(new_pos)
                        reconstructed_numbers.append(asym_num)

                # Check if we get the same number of atoms
                if len(reconstructed_positions) >= original_atom_count:
                    ui.ok(
                        f"Symmetry validation: Generated {len(reconstructed_positions)} positions from {len(unique_indices)} asymmetric atoms"
                    )
                    ui.print(f"  Original structure had {original_atom_count} atoms")
                else:
                    ui.warn(
                        f"⚠️  Symmetry validation: Only generated {len(reconstructed_positions)} positions, expected {original_atom_count}"
                    )

            except Exception as e:
                ui.warn(f"⚠️  Symmetry validation failed: {e}")

        ui.ok(f"Successfully reduced structure to asymmetric unit.")
        return new_cif_data

    except EOFError:
        # Answers piped into an interactive run ran out: what an unattended
        # run does, as it would have done with no answers at all
        ui.warn("No answer left on stdin (end of input) - taking the "
                "unattended choice for this structure.")
        return verify_and_reduce_to_asymmetric_unit(
            cif_data, tolerance, validate_symmetry, interactive=False)
    except Exception as e:
        ui.err(f"❌ Error during symmetry analysis: {e}")
        ui.print("Using all atoms from the CIF file.")
        return cif_data


def reduce_to_asymmetric_unit(cif_data, validate_symmetry=False):
    """
    Legacy function - now calls the enhanced verification function
    """
    return verify_and_reduce_to_asymmetric_unit(cif_data, 1e-5, validate_symmetry)


# Two atoms of one element closer than this (Angstrom) are the same atom.
SLAB_SAME_ATOM_TOL_ANG = 1e-2


def _distinct_symops(ops):
    """(rotation, translation) pairs, one per operation modulo the lattice."""
    seen = {}
    for rot, trans in ops:
        rot = np.rint(np.asarray(rot, dtype=float)).astype(int)
        trans = np.asarray(trans, dtype=float) % 1.0
        trans[np.isclose(trans, 1.0, atol=1e-6)] = 0.0
        key = (tuple(rot.ravel()), tuple(np.round(trans, 6)))
        seen.setdefault(key, (rot, trans))
    return list(seen.values())


def _rotation_types(ops):
    """Sorted (determinant, trace) of every operation's rotation.

    Both are unchanged by a change of axes, so two sets of operators that are
    the same group in different orientations give the same list.
    """
    return sorted(
        (int(round(np.linalg.det(rot))), int(np.trace(rot))) for rot, _ in ops
    )


def _layer_group_rotation_types(layer_group):
    """(determinant, trace) of the layer group's operations (conventional cell).

    Appendix A.2 pairs every layer group with the space group whose operators,
    in some orientation, are the layer group's; the orientation changes
    neither how many there are nor what kind each one is.
    """
    from ase.spacegroup import Spacegroup

    number = int(LAYER_GROUP_ROWS[layer_group - 1][3].strip("()"))
    return _rotation_types(_distinct_symops(Spacegroup(number).get_symop()))


def slab_symmetry_unique_atoms(cif_data, layer_group):
    """Drop the atoms that the slab's layer group generates from earlier ones.

    A SLAB record lists "NATR number of non-equivalent atoms in the asymmetric
    unit" (CRYSTAL23 manual page 21), and CRYSTAL generates the rest. The
    atoms handed over are normally already the asymmetric unit of the 3D
    space group, but not always: the batch path keeps the whole cell when
    spglib and the CIF disagree, or when write_only_unique is off.

    The operators are the CIF's own (cif_data["cif_symops"], or the space
    group's standard ones for data built without a CIF) that leave the plane
    in place: no mixing of z with x and y, and no translation along z. They
    are used only when they match the named layer group's in number and kind
    (the determinant and trace of each rotation, which no choice of axes
    changes) - then they are that group, as the caller asserted by naming
    it. Otherwise
    nothing is dropped on their say-so and a warning says so.

    Returns (atomic_numbers, symbols, positions), in the input order, keeping
    the first atom of every orbit.
    """
    numbers = list(cif_data["atomic_numbers"])
    symbols = list(cif_data["symbols"])
    positions = [list(map(float, p)) for p in cif_data["positions"]]
    if layer_group == 1 or len(numbers) < 2:
        return numbers, symbols, positions

    ops = cif_data.get("cif_symops")
    try:
        if not ops:
            from ase.spacegroup import Spacegroup

            ops = Spacegroup(int(cif_data["spacegroup"])).get_symop()
        layer_ops = [
            (rot, trans)
            for rot, trans in _distinct_symops(ops)
            if rot[0, 2] == 0 and rot[1, 2] == 0
            and rot[2, 0] == 0 and rot[2, 1] == 0
            and abs(trans[2]) < 1e-6
        ]
        expected = _layer_group_rotation_types(layer_group)
    except Exception as e:
        ui.warn(
            f"Warning: could not read the symmetry operators to check the "
            f"atoms against layer group {layer_group} ({e}); writing the "
            f"atoms as given."
        )
        return numbers, symbols, positions

    if _rotation_types(layer_ops) != expected:
        ui.warn(
            f"Warning: the structure's in-plane operators ({len(layer_ops)}) "
            f"are not those of layer group {layer_group} ({len(expected)}), so "
            f"they cannot tell which atoms it generates; writing the "
            f"{len(numbers)} atoms as given. CRYSTAL generates more from any "
            f"of them that are equivalent in layer group {layer_group}."
        )
        return numbers, symbols, positions

    from ase.geometry import cellpar_to_cell

    lattice = cellpar_to_cell([
        cif_data["a"], cif_data["b"], cif_data["c"],
        cif_data["alpha"], cif_data["beta"], cif_data["gamma"],
    ])
    frac = np.asarray(positions, dtype=float)
    kept = []
    for i in range(len(numbers)):
        duplicate = False
        for k in kept:
            if numbers[k] != numbers[i]:
                continue
            for rot, trans in layer_ops:
                d = rot @ frac[k] + trans - frac[i]
                d -= np.rint(d)
                if np.linalg.norm(d @ lattice) < SLAB_SAME_ATOM_TOL_ANG:
                    duplicate = True
                    break
            if duplicate:
                break
        if not duplicate:
            kept.append(i)

    if len(kept) < len(numbers):
        ui.print(
            f"Layer group {layer_group}: {len(numbers) - len(kept)} of "
            f"{len(numbers)} atoms are generated by its operators; writing "
            f"the {len(kept)} symmetry-unique ones."
        )
    return (
        [numbers[i] for i in kept],
        [symbols[i] for i in kept],
        [positions[i] for i in kept],
    )


# Decks below three dimensions of a CIF that has symmetry
# ------------------------------------------------------
# A deck without symmetry (MOLECULE; SLAB or POLYMER with group 1 named) lists every atom of the cell. A
# SLAB deck in a layer group is written when the slab has that group's operators as CRYSTAL reads them
# (mace.utils.setting.LAYER_SETTING_PROVED: measured with CRYSTAL, group by group); a POLYMER deck in a
# named rod group above 1 when the chain's axis runs through the cell origin, where CRYSTAL puts it.
GROUP1_EVERY_ATOM = "{kind} deck: every atom of the cell is written ({group} group 1)"
_GROUP1_WORD = {"MOLECULE": "point", "SLAB": "layer", "POLYMER": "rod"}
LAYER_OTHER_GROUP = ("layer group {named} was {how}, but this slab is layer group {found} ({symbol}) at a "
                     "tolerance of {tol:g} Å: name that group, raise `symmetry_tolerance`, or write layer group 1")
LAYER_TURNED = ("this slab is turned against the axes of layer group {n} as CRYSTAL reads it ({symbol}), so "
                "CRYSTAL would build another slab: rewrite the structure with {change}, or write layer group 1")
LAYER_SHIFTED = ("this slab is shifted against the origin of layer group {n} as CRYSTAL reads it ({symbol}), so "
                 "CRYSTAL would build another slab: rewrite the structure with its {change}, or write layer "
                 "group 1")
LAYER_OFF_AXES = ("this slab is not on the axes and origin of layer group {n} as CRYSTAL reads it ({symbol}), so "
                  "CRYSTAL would build another slab: write layer group 1")
LAYER_OFF_PLANE = ("the layer is not centered on z = 0 or 1/2 of the cell (the plane of layer group {n} is at "
                   "z = {z:.4f}): move the layer there, or write layer group 1")
LAYER_NOT_CHECKED = ("layer group {n} as named: MACE did not check its axes ({why}); `mace preflight` shows what "
                     "CRYSTAL builds")
ROD_OFF_AXIS = ("the chain's axis is not on the cell origin: move the chain so its axis runs through "
                "y = z = 0, or write rod group 1")
ROD_FROM_ORIGIN = ("Rod group {n}: y and z are distances from the cell origin; `mace preflight` shows what "
                   "CRYSTAL builds")


def group1_deck(options):
    """The deck's kind when it is written from every atom of the cell whatever the CIF's group: MOLECULE (in
    point group 1, or in the molecule's own point group: molecule_deck_group), or SLAB / POLYMER with group 1
    named in the options; else None."""
    kind = str((options or {}).get("dimensionality", "CRYSTAL")).upper()
    if kind == "MOLECULE":
        return kind
    key = {"SLAB": "layer_group", "POLYMER": "rod_group"}.get(kind)
    group = (options or {}).get(key) if key else None
    if group is None or isinstance(group, bool):
        return None
    try:
        return kind if int(group) == 1 else None
    except (TypeError, ValueError):
        return None


def molecule_deck_group(cif_data, options, starting_spins=False):
    """The point group create_d12_file writes a MOLECULE deck of cif_data's atoms in (molecule_point_group on the
    molecule joined across the cell's faces, from the same inputs): 1 for a deck without symmetry, a refused one
    or a rejoin setting create_d12_file refuses. Asked before the symmetry step, whose space group lines are
    about a deck that a molecule in a point group above 1 is not written as."""
    from ase.data import covalent_radii
    from mace.core.whole import CONTACT_PAD, whole
    from mace.utils.folder_settings import rejoin_setting      # the one reader, as create_d12_file's
    options = options or {}
    try:
        rejoin, margin = rejoin_setting(options.get("rejoin"), options.get("rejoin_margin"))
    except ValueError:
        return 1
    a, b, c = cif_data["a"], cif_data["b"], cif_data["c"]
    numbers = list(cif_data["atomic_numbers"])
    joined = whole([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]],
                   [[p[0] * a, p[1] * b, p[2] * c] for p in cif_data["positions"]], (False, False, False),
                   [float(covalent_radii[int(z)]) for z in numbers], rejoin=rejoin,
                   contact_pad=CONTACT_PAD if margin is None else margin)
    external = options.get("basis_set_type") == "EXTERNAL"
    choice = molecule_point_group(
        [z + 200 if external and z in ECP_ELEMENTS_EXTERNAL else z for z in numbers], list(cif_data["symbols"]),
        joined.positions, options,
        per_atom=(("starting spins",) if starting_spins else ()) + tuple(options.get("single_atom_settings") or ()))
    return 1 if choice.refusal else choice.number


def cell_atoms_of(cif_data):
    """(atomic numbers, fractional positions) of every atom cif_data holds now, as copies."""
    return (list(cif_data["atomic_numbers"]), [[float(v) for v in p] for p in cif_data["positions"]])


# The point group of a MOLECULE deck
# ---------------------------------
# A closed-shell molecule whose symmetry is exact is written in the point group MACE finds
# (mace.utils.lowdim_groups: CRYSTAL's 47 groups, each one's operations checked against a CRYSTAL run):
# the deck lists the symmetry-unique atoms on CRYSTAL's axes for the group, so the molecule is moved
# rigidly, and the log says so. `low_dim_symmetry: NONE` writes every atom in point group 1, as before; a
# named `point_group` wins. Every other case is written in point group 1 with one line that says why.
LOW_DIM_SYMMETRY = ("AUTO", "NONE")
POINT_FOUND = "Point group {n} ({name}) found: {unique} unique atom{s} of {atoms}"
POINT_MOVED = ". The molecule was moved to CRYSTAL's axes: {axes}."
POINT_IN_PLACE = ". The molecule is on CRYSTAL's axes for this group already."
POINT_AXES_NOTE = "Coordinates and tensor components in the output refer to these axes."
POINT_NONE = "written without symmetry; set `low_dim_symmetry: AUTO` to use it"
POINT_OPEN_SHELL = ("open-shell: written without symmetry so the state may lower it; name `point_group` to "
                    "force it")
POINT_PER_ATOM = "{what} are set on single atoms: written without symmetry"
POINT_P1 = "symmetry handling is P1: written without symmetry"
POINT_ONLY_NAMED = ("CRYSTAL's icosahedral groups are used only when named: written without symmetry; set "
                    "`point_group: {n}` to use it")
POINT_NO_PROOF = "its unique atoms do not give the molecule back within {tol:g} Å: written without symmetry"
POINT_NOT_PROVED = "CRYSTAL's operations for this group are not checked ({proved}): written without symmetry"
POINT_NO_ROW = "Point group {name} found: {reason}: written without symmetry"
POINT_SINGLE_ATOM = "Point group: a single atom is always written without symmetry"
POINT_NEAREST = ("Point group: no symmetry within {tol:g} Å; nearest: {name}, off by {miss:.4f} Å: written "
                 "without symmetry (symmetrize the structure to use the group)")
#: a molecule in a point group above 1, for the space group lines of the symmetry step (no warning: the deck is right)
POINT_NOT_SPACE = "Point group {n} ({name}) is used for the molecule, not the CIF's space group {sg}"
POINT_BAD_OPTION = "low_dim_symmetry must be one of {values} (got {value!r})"
POINT_BAD_GROUP = "options['point_group'] = {value!r} is not a MOLECULE group number (1-47, manual Appendix A.4)."
POINT_NAMED_REFUSAL = ("point group {n} ({name}) was named, but it is not this molecule's symmetry at a "
                       "tolerance of {tol:g} Å; MACE found {found}: name that group, or leave `point_group` "
                       "unset")
POINT_NAMED_NO_PROOF = ("point group {n} ({name}) was named, but {why}: leave `point_group` unset (the deck "
                        "is then written without symmetry)")
#: the start of every line above, for the routes that pick the converter's lines out of its log
POINT_LINE_STARTS = ("Point group ", "Point group: ", POINT_AXES_NOTE)


class PointChoice(NamedTuple):
    """What ``molecule_point_group`` decides: the group number to write (1: every atom as before), the
    indices of the unique atoms and their coordinates (Å, CRYSTAL's axes, ten decimals) when it is above 1,
    the lines to print, and the refusal (no deck) or None."""
    number: int
    unique: Optional[Tuple[int, ...]]
    coords: Optional[List[List[float]]]
    lines: List[str]
    refusal: Optional[str]


def low_dim_symmetry_of(options, kind):
    """(AUTO or NONE for a deck of ``kind``, None) from the options, else the default
    (mace.utils.lowdim_groups.LOW_DIM_SYMMETRY_DEFAULT); (None, the refusal) for another value."""
    from mace.utils import lowdim_groups as lg
    value = (options or {}).get("low_dim_symmetry")
    if value in (None, ""):
        return lg.LOW_DIM_SYMMETRY_DEFAULT.get(kind, "NONE"), None
    mode = str(value).upper()
    if mode not in LOW_DIM_SYMMETRY:
        return None, POINT_BAD_OPTION.format(values=", ".join(LOW_DIM_SYMMETRY), value=value)
    return mode, None


def _point_name(found):
    """The Schoenflies symbol of CRYSTAL's group, with the molecule's own for a linear molecule."""
    from mace.utils import lowdim_groups as lg
    row = lg.group_symbols("point", found.number)[1]
    if found.schoenflies != row:
        return f"{row}, a subgroup of the linear molecule's {found.schoenflies}"
    return row


def _point_not_space(number, space_group):
    """POINT_NOT_SPACE for a deck in CRYSTAL's point group ``number`` of a CIF in ``space_group``."""
    from mace.utils import lowdim_groups as lg
    return POINT_NOT_SPACE.format(n=number, name=lg.group_symbols("point", number)[1], sg=space_group)


def _written_point_atoms(found, species, xyz, tol):
    """The unique atoms as the deck holds them (ten decimals), or None unless they, expanded by the group's
    operations as CRYSTAL expands them, are the molecule atom for atom within CRYSTAL's merge tolerance."""
    from mace.utils import lowdim_groups as lg
    coords = np.round(lg.unique_atoms(found, xyz, tolerance=tol), 10) + 0.0
    keys = [species[i] for i in found.unique]
    got_s, got_p = lg.expand("point", found.number, list(range(len(keys))), coords)
    moved = lg.moved_positions(found, xyz)
    if len(got_p) != len(moved):
        return None
    taken = set()
    for k, p in zip(got_s, got_p):
        same = [i for i in range(len(moved)) if species[i] == keys[k] and i not in taken]
        if not same:
            return None
        d = np.linalg.norm(moved[same] - p, axis=1)
        j = int(d.argmin())
        if d[j] > lg.MERGE_TOLERANCE:
            return None
        taken.add(same[j])
    return coords.tolist()


def molecule_point_group(z_labels, symbols, xyz, options, per_atom=()):
    """The point group a MOLECULE deck is written in (a PointChoice).

    ``z_labels`` are the atomic numbers as the deck writes them and ``symbols`` the atoms' labels: two atoms
    are the same species only when both agree. ``xyz``: the whole molecule, Å. ``per_atom``: what the deck
    sets on single atoms beside the options read here ("starting spins")."""
    from mace.utils import lowdim_groups as lg

    options = options or {}
    mode, refusal = low_dim_symmetry_of(options, "MOLECULE")
    if refusal:
        return PointChoice(1, None, None, [], refusal)
    named = options.get("point_group")
    if named is not None:
        try:
            named = None if isinstance(named, bool) else int(named)
        except (TypeError, ValueError):
            named = None
        if named is None or not 1 <= named <= 47:
            return PointChoice(1, None, None, [], POINT_BAD_GROUP.format(value=options["point_group"]))
    tol = min(float(options.get("symmetry_tolerance", 1e-5) or 1e-5), lg.MERGE_TOLERANCE)
    species = [(int(z), str(s)) for z, s in zip(z_labels, symbols)]
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    if named == 1:
        return PointChoice(1, None, None, [], None)

    def head(found):
        return POINT_FOUND.format(n=found.number, name=_point_name(found), unique=len(found.unique),
                                  s="" if len(found.unique) == 1 else "s", atoms=len(xyz))

    def used(found, coords):
        moved = not (np.allclose(found.move, np.eye(3), atol=1e-9) and np.allclose(found.offset, 0.0, atol=1e-9))
        if not moved:
            return PointChoice(found.number, tuple(found.unique), coords, [head(found) + POINT_IN_PLACE], None)
        axes = lg.point_axes_in_words(found.number, linear=found.schoenflies.startswith(("C_∞", "D_∞")))
        text = head(found) + POINT_MOVED.format(axes=", ".join(w for w in ("center at the origin", axes) if w))
        return PointChoice(found.number, tuple(found.unique), coords, [text, POINT_AXES_NOTE], None)

    # what the deck sets on single atoms, numbered on every atom of the molecule (fixed atoms: below, and
    # for a named group by deck_orbit_sizes)
    single = ["site states"] if options.get("site_states") else []
    single.extend(w for w in per_atom if w not in single)
    if options.get(ATOMSPIN_KEY) not in (None, "", "none", {}) and "starting spins" not in single:
        single.append("starting spins")
    if not single and charge_options_requested(options):
        single.append("charge options")

    if named is not None:
        name = lg.group_symbols("point", named)[1]
        if single:
            return PointChoice(1, None, None, [], POINT_NAMED_NO_PROOF.format(
                n=named, name=name, why=f"{single[0]} are set on single atoms"))
        found = lg.as_point_group(xyz, species, named, tol)
        if found is None:
            own = lg.find(xyz, species, tolerance=tol)
            if own.number > 1:
                what = f"point group {own.number} ({_point_name(own)})"
            else:
                what = "no symmetry" if own.order == 1 else f"{own.schoenflies}, which has no row in CRYSTAL's table"
            return PointChoice(1, None, None, [], POINT_NAMED_REFUSAL.format(n=named, name=name, tol=tol, found=what))
        found = lg.on_axes(found, xyz, species, tolerance=tol)
        if not found.proved:
            return PointChoice(1, None, None, [], POINT_NAMED_NO_PROOF.format(
                n=named, name=name, why=f"CRYSTAL's operations for it are not checked ({lg.PROVED_WITH})"))
        coords = _written_point_atoms(found, species, xyz, tol)
        if coords is None:
            return PointChoice(1, None, None, [], POINT_NAMED_NO_PROOF.format(
                n=named, name=name, why=f"its unique atoms do not give the molecule back within "
                                        f"{lg.MERGE_TOLERANCE:g} Å"))
        return used(found, coords)

    found = lg.find(xyz, species, tolerance=tol)
    if len(xyz) == 1:
        return PointChoice(1, None, None, [POINT_SINGLE_ATOM], None)
    if found.number == 1:
        if found.order > 1:
            return PointChoice(1, None, None, [POINT_NO_ROW.format(name=found.schoenflies, reason=(
                found.reason or "").replace(found.schoenflies + " has", "it has"))], None)
        if found.nearest:
            return PointChoice(1, None, None, [POINT_NEAREST.format(tol=tol, name=found.nearest[0],
                                                                    miss=found.nearest[1])], None)
        return PointChoice(1, None, None, [], None)

    def not_used(why):
        return PointChoice(1, None, None, [head(found) + "; " + why], None)

    if mode == "NONE":
        return not_used(POINT_NONE)
    if str(options.get("symmetry_handling", "")).upper() == "P1":
        return not_used(POINT_P1)
    if found.number in lg.POINT_GROUPS_ONLY_WHEN_NAMED:
        return not_used(POINT_ONLY_NAMED.format(n=found.number))
    if not found.proved:
        return not_used(POINT_NOT_PROVED.format(proved=lg.PROVED_WITH))
    if (options.get("optimization_settings") or {}).get("fixed_atoms"):
        return not_used(POINT_PER_ATOM.format(what="fixed atoms"))
    if single:
        return not_used(POINT_PER_ATOM.format(what=single[0]))
    try:
        locked = float(options.get("spinlock") or 0) != 0.0
    except (TypeError, ValueError):
        locked = True
    if locked or sum(int(z) % 100 for z in z_labels) % 2:
        return not_used(POINT_OPEN_SHELL)
    # of each orbit the atom on a coordinate plane or axis, when it has one
    found = lg.on_axes(found, xyz, species, tolerance=tol)
    coords = _written_point_atoms(found, species, xyz, tol)
    if coords is None:
        return not_used(POINT_NO_PROOF.format(tol=lg.MERGE_TOLERANCE))
    return used(found, coords)


# The rod group of a POLYMER deck
# -------------------------------
# A closed-shell chain whose symmetry is exact is written in the rod group MACE finds (mace.utils.lowdim_groups:
# CRYSTAL's 99 rod groups, each one's operations checked against a CRYSTAL run), as a molecule is in its point
# group: the deck lists the symmetry-unique atoms on CRYSTAL's axes for the group (the chain's axis on
# y = z = 0, x along it), so the chain is moved rigidly, and the log says so. `low_dim_symmetry: NONE` writes
# the deck written before; a named `rod_group` keeps its own rules (rod_deck_refusal). Every other case is
# written as before, with one line that says why.
ROD_FOUND = "Rod group {n} ({symbol}) found: {unique} unique atom{s} of {atoms}"
ROD_MOVED = ". The chain was moved to CRYSTAL's axes: {moves}."
ROD_IN_PLACE = ". The chain is on CRYSTAL's axes for this group already."
ROD_OPEN_SHELL = "open-shell: written without symmetry so the state may lower it"
ROD_NO_PROOF = "its unique atoms do not give the chain back within {tol:g} Å: written without symmetry"
ROD_NO_ROW = "Rod group: {reason}; written without symmetry"
ROD_NEAREST = ("Rod group: no symmetry within {tol:g} Å; nearest: {name}, off by {miss:.4f} Å: written "
               "without symmetry (symmetrize the structure to use the group)")
#: a chain's frequency deck is written in rod group 1 by default: CRYSTAL23 1.0.1's frequency calculation in
#: rod groups 30 and 21 lost the zero mode of the turn about the axis and got modes of some irreps wrong by up to
#: 569 cm-1 against the same chain in rod group 1 (tests/data/lowdim_groups/freq_chains/README.md)
ROD_FREQ_GROUP1 = ("Frequencies: written in rod group 1 with every atom (rod group {n}'s {unique} unique atom{s} "
                   "expanded by its operations to {atoms}): CRYSTAL23's frequency calculation in a rod group was "
                   "found to give wrong modes (tests/data/lowdim_groups/freq_chains); `freq_rod_group: KEEP` keeps "
                   "the group")
#: the calculation types whose decks run CRYSTAL's frequency calculation
ROD_FREQ_TYPES = ("FREQ", "QHA")
#: the option that keeps the rod group in a chain's frequency deck (MARCUS_RULINGS round 206, 17 a; decision 58):
#: NONE, the default, writes rod group 1 with every atom (ROD_FREQ_GROUP1); KEEP writes the deck in the group
FREQ_ROD_GROUP = ("NONE", "KEEP")
FREQ_ROD_GROUP_BAD = "freq_rod_group must be one of {values} (got {value!r})"
#: a frequency deck kept in its rod group: what was measured for such a group (freq_chains/README.md) and the guard
ROD_FREQ_KEPT = ("Frequencies: written in rod group {n} ({symbol}), as `freq_rod_group: KEEP` asks: {measured}; "
                 "MACE checks the output's zero modes as for every chain")
ROD_FREQ_KEPT_SCREW = ("CRYSTAL23's frequencies were found wrong in rod groups with a screw axis along the chain "
                       "(rod groups 21 and 30, tests/data/lowdim_groups/freq_chains), and this group has one")
ROD_FREQ_KEPT_PLAIN = ("of the rod groups without a screw axis only rod group 14 was compared with rod group 1 "
                       "(within 0.13 cm-1, tests/data/lowdim_groups/freq_chains)")
#: the start of every line above, for the routes that pick the converter's lines out of its log
ROD_LINE_STARTS = ("Rod group ", "Rod group: ", POINT_AXES_NOTE, "Frequencies: written in rod group ")
#: a named rod group whose records are images of each other only approximately: CRYSTAL keeps an image and a record
#: farther apart than about 7.1e-5 A as two atoms (tests/data/lowdim_groups/c2/named_rod_noisy.txt: 8 atoms)
ROD_NAMED_REFUSAL = ("rod group {n} ({symbol}) was named, but the chain's atoms are its images only within {dev:.1e} Å, "
                     "more than `symmetry_tolerance` ({tol:g} Å), so CRYSTAL would build atoms the file does not have: "
                     "symmetrize the structure, or raise `symmetry_tolerance` to at least {dev:.1e} Å if that is meant")
#: added when the chain has the named group exactly about an axis parallel to x off the cell origin (what AUTO finds)
ROD_NAMED_OFF_ORIGIN = ("; the chain has rod group {n} exactly about an axis {off:.1e} Å from y = z = 0, where CRYSTAL "
                        "puts it: set `low_dim_symmetry: AUTO` to write it on CRYSTAL's axes")


def named_rod_records(cif_data, options, atomic_numbers, symbols, positions, rod_yz, number, lengths, external):
    """(atomic numbers, symbols, positions, y and z from the origin, None) of a deck in the named rod group
    ``number``: one atom per orbit of the group's operations on every atom of the cell (y, z from the cell origin,
    as a2's route writes them), proved to expand to exactly that cell (mace.utils.lowdim_groups.proof at
    `symmetry_tolerance`); (..., the refusal) when the atoms are the group's images only beyond it."""
    from mace.utils import lowdim_groups as lg
    a, b, c = lengths
    cell = cif_data.get("cell_atoms")
    if cell is not None and len(cif_data.get("cell_symbols") or ()) == len(cell[0]):
        numbers, fractions, labels = list(cell[0]), [list(p) for p in cell[1]], list(cif_data["cell_symbols"])
        yz = polymer_yz_about_origin(fractions, b, c)
    else:
        # the cell's atoms are not known (a caller with the records only): the chain CRYSTAL builds from them
        idx, built = lg.expand("rod", number, list(range(len(positions))),
                               [[p[0] * a, q[0], q[1]] for p, q in zip(positions, rod_yz)], period=a)
        numbers, labels = [atomic_numbers[k] for k in idx], [symbols[k] for k in idx]
        fractions = [[q[0] / a, q[1] / b, q[2] / c] for q in built.tolist()]
        yz = [(q[1], q[2]) for q in built.tolist()]
    xyz = np.array([[p[0] * a, q[0], q[1]] for p, q in zip(fractions, yz)], float)
    species = [(z + 200 if external and z in ECP_ELEMENTS_EXTERNAL else int(z), str(s)) for z, s in zip(numbers, labels)]
    tol = float(options.get("symmetry_tolerance", 1e-5) or 1e-5)
    found = lg.as_rod_group(xyz, species, number, a, tol)
    if found is None or not lg.proof(found, xyz, species, period=a, tolerance=tol):
        refusal = ROD_NAMED_REFUSAL.format(
            n=number, symbol=lg.group_symbols("rod", number)[0], dev=lg.rod_misfit(xyz, species, number, a), tol=tol)
        own = lg.find(xyz, species, pbc=(True, False, False), cell=a, tolerance=tol)
        if own.number == int(number) and np.allclose(own.move, np.eye(3), atol=1e-9):
            refusal += ROD_NAMED_OFF_ORIGIN.format(n=number, off=float(np.linalg.norm(own.offset[1:])))
        return None, None, None, None, refusal
    found = lg.on_axes(found, xyz, species, period=a, tolerance=tol)
    exact = lg.unique_atoms(found, xyz, period=a, tolerance=tol)
    keep = list(found.unique)
    return ([numbers[i] for i in keep], [labels[i] for i in keep], [fractions[i] for i in keep],
            [(float(q[1]), float(q[2])) for q in exact], None)


def rod_freq_expanded(number, records, period):
    """(the lines' text, every atom of the cell) for a chain's frequency deck whose rod group would be ``number``
    (above 1): ``records`` the unique atoms as (x Å, y Å, z Å) on CRYSTAL's axes, expanded by the group's
    operations as CRYSTAL builds the chain (mace.utils.lowdim_groups.expand); the atoms as (record index,
    (x Å, y Å, z Å))."""
    from mace.utils import lowdim_groups as lg
    idx, xyz = lg.expand("rod", int(number), list(range(len(records))), np.asarray(records, float), period=period)
    # images of different records on the same spot are one atom, as CRYSTAL builds them (a named rod group's
    # deck of a P1 CIF lists every atom: tests/data/lowdim_groups/c2/named_rod_p1.txt)
    every = []
    for k, q in zip(idx, np.asarray(xyz, float)):
        same = False
        for _k, p in every:
            d = q - np.asarray(p)
            d[0] -= period * round(d[0] / period)
            same = same or float(np.linalg.norm(d)) <= lg.MERGE_TOLERANCE
        if not same:
            every.append((k, q.tolist()))
    unique = len({k for k, _ in every})
    text = ROD_FREQ_GROUP1.format(n=number, unique=unique, s="" if unique == 1 else "s", atoms=len(every))
    return text, every


def freq_rod_group_of(options):
    """(``freq_rod_group`` of the options in upper case, None) or (None, the refusal); NONE when not set."""
    value = (options or {}).get("freq_rod_group")
    if value in (None, ""):
        return "NONE", None
    if isinstance(value, str) and value.strip().upper() in FREQ_ROD_GROUP:
        return value.strip().upper(), None
    return None, FREQ_ROD_GROUP_BAD.format(values=", ".join(FREQ_ROD_GROUP), value=value)


def rod_freq_kept(number):
    """The line of a chain's frequency deck written in its rod group ``number`` (``freq_rod_group: KEEP``): a
    screw axis along the chain (the symbol's first part after P is n_m, as 21 in P 21/m 2/m 2/a) was measured
    wrong, a group without one only in rod group 14."""
    from mace.utils import lowdim_groups as lg
    symbol = lg.group_symbols("rod", int(number))[0]
    first = symbol.split()[1].split("/")[0]
    screw = len(first) == 2 and first.isdigit()
    return ROD_FREQ_KEPT.format(n=int(number), symbol=symbol,
                                measured=ROD_FREQ_KEPT_SCREW if screw else ROD_FREQ_KEPT_PLAIN)


class RodChoice(NamedTuple):
    """What ``chain_rod_group`` decides: the rod group to write (1: the deck written before), the indices of
    the unique atoms and their coordinates (x a fraction of the cell, y and z in Å; CRYSTAL's axes, ten
    decimals) when it is above 1, the lines to print, and the refusal (no deck) or None."""
    number: int
    unique: Optional[Tuple[int, ...]]
    coords: Optional[List[List[float]]]
    lines: List[str]
    refusal: Optional[str]


def _written_rod_atoms(found, species, xyz, period, tol):
    """The unique atoms as the deck holds them (x / period and y, z in Å, ten decimals), or None unless they,
    expanded by the group's operations as CRYSTAL expands them, are the chain's atoms of one cell atom for
    atom within CRYSTAL's merge tolerance (x modulo the cell)."""
    from mace.utils import lowdim_groups as lg
    exact = lg.unique_atoms(found, xyz, period=period, tolerance=tol)
    coords = np.column_stack([np.round(exact[:, 0] / period, 10), np.round(exact[:, 1:], 10)]) + 0.0
    keys = [species[i] for i in found.unique]
    back = np.column_stack([coords[:, 0] * period, coords[:, 1:]])
    got_s, got_p = lg.expand("rod", found.number, list(range(len(keys))), back, period=period)
    moved = lg.moved_positions(found, xyz)
    if len(got_p) != len(moved):
        return None
    taken = set()
    for k, p in zip(got_s, got_p):
        same = [i for i in range(len(moved)) if species[i] == keys[k] and i not in taken]
        if not same:
            return None
        d = moved[same] - p
        d[:, 0] -= period * np.round(d[:, 0] / period)
        d = np.linalg.norm(d, axis=1)
        j = int(d.argmin())
        if d[j] > lg.MERGE_TOLERANCE:
            return None
        taken.add(same[j])
    return coords.tolist()


def _rod_move_in_words(found, period):
    """The rigid move of a chain onto CRYSTAL's axes, in words: the axis to y = z = 0, the turn about x (and
    the half turn that reverses the chain, when there is one), the shift along x (within half a cell)."""
    import math
    move, offset = np.asarray(found.move, float), np.asarray(found.offset, float)
    words = []
    if np.abs(offset[1:]).max() > 1e-9:
        words.append("its axis on y = z = 0")
    turn = move[1:, 1:] if move[0, 0] > 0 else move[1:, 1:] @ np.diag([-1.0, 1.0])
    angle = math.degrees(math.atan2(turn[1, 0], turn[0, 0]))
    if abs(angle) > 1e-6:
        words.append(f"turned {angle:.1f}° about x")
    if move[0, 0] < 0:
        words.append("turned end over end (x reversed)")
    shift = float(offset[0]) - period * round(float(offset[0]) / period)
    if abs(shift) > 1e-9:
        words.append(f"{shift:.4f} Å along x")
    return words


def _chain_choice(cif_data, options, atomic_numbers, symbols, positions, lengths, external, rejoin,
                  rejoin_margin):
    """(chain_rod_group's RodChoice, the whole-chain helper's result) for a POLYMER deck whose rod group is not
    named, on every atom of the cell (cif_data["cell_atoms"], else the deck's own atoms when the CIF's group
    is P1); (None, None) when the cell's atoms are not known."""
    from ase.data import covalent_radii
    from mace.core.whole import CONTACT_PAD, whole
    cell = cif_data.get("cell_atoms")
    if cell is not None and len(cif_data.get("cell_symbols") or ()) == len(cell[0]):
        numbers, fractions, labels = list(cell[0]), [list(p) for p in cell[1]], list(cif_data["cell_symbols"])
    elif cif_data.get("spacegroup", 1) == 1:
        numbers, fractions, labels = list(atomic_numbers), [list(p) for p in positions], list(symbols)
    else:
        return None, None
    a, b, c = lengths
    joined = whole([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]],
                   [[p[0] * a, p[1] * b, p[2] * c] for p in fractions], (True, False, False),
                   [float(covalent_radii[int(z)]) for z in numbers], rejoin=rejoin,
                   contact_pad=CONTACT_PAD if rejoin_margin is None else rejoin_margin)
    choice = chain_rod_group(
        [z + 200 if external and z in ECP_ELEMENTS_EXTERNAL else z for z in numbers], labels, joined.positions,
        a, options, per_atom=(("starting spins",) if cif_data.get("starting_spins") else ())
        + tuple(options.get("single_atom_settings") or ()))
    if choice.number != 1:
        choice = choice._replace(unique=(numbers, labels, choice.unique))
    return choice, joined


def chain_rod_group(z_labels, symbols, xyz, period, options, per_atom=()):
    """The rod group a POLYMER deck is written in when ``rod_group`` is not named (a RodChoice).

    ``z_labels`` are the atomic numbers as the deck writes them and ``symbols`` the atoms' labels: two atoms
    are the same species only when both agree. ``xyz``: every atom of one cell of the chain, Å, x along the
    chain (the cell's a), y and z made whole. ``period``: the cell's length along x. ``per_atom``: what the
    deck sets on single atoms beside the options read here ("starting spins")."""
    from mace.utils import lowdim_groups as lg

    options = options or {}
    mode, refusal = low_dim_symmetry_of(options, "POLYMER")
    if refusal:
        return RodChoice(1, None, None, [], refusal)
    tol = min(float(options.get("symmetry_tolerance", 1e-5) or 1e-5), lg.MERGE_TOLERANCE)
    species = [(int(z), str(s)) for z, s in zip(z_labels, symbols)]
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    period = float(period)
    found = lg.find(xyz, species, pbc=(True, False, False), cell=period, tolerance=tol)
    if found.number == 1:
        if found.order > 1:
            return RodChoice(1, None, None, [ROD_NO_ROW.format(reason=found.reason)], None)
        if found.nearest:
            return RodChoice(1, None, None, [ROD_NEAREST.format(tol=tol, name=found.nearest[0],
                                                                miss=found.nearest[1])], None)
        return RodChoice(1, None, None, [], None)

    def head(f):
        return ROD_FOUND.format(n=f.number, symbol=f.symbol, unique=len(f.unique),
                                s="" if len(f.unique) == 1 else "s", atoms=len(xyz))

    def not_used(why):
        return RodChoice(1, None, None, [head(found) + "; " + why], None)

    if mode == "NONE":
        return not_used(POINT_NONE)
    if str(options.get("symmetry_handling", "")).upper() == "P1":
        return not_used(POINT_P1)
    if not found.proved:
        return not_used(POINT_NOT_PROVED.format(proved=lg.PROVED_WITH))
    if (options.get("optimization_settings") or {}).get("fixed_atoms"):
        return not_used(POINT_PER_ATOM.format(what="fixed atoms"))
    single = ["site states"] if options.get("site_states") else []
    single.extend(w for w in per_atom if w not in single)
    if options.get(ATOMSPIN_KEY) not in (None, "", "none", {}) and "starting spins" not in single:
        single.append("starting spins")
    if not single and charge_options_requested(options):
        single.append("charge options")
    if single:
        return not_used(POINT_PER_ATOM.format(what=single[0]))
    try:
        locked = float(options.get("spinlock") or 0) != 0.0
    except (TypeError, ValueError):
        locked = True
    if locked or sum(int(z) % 100 for z in z_labels) % 2:
        return not_used(ROD_OPEN_SHELL)
    # of each orbit the atom on a coordinate plane or axis (y or z zero), when it has one
    found = lg.on_axes(found, xyz, species, period=period, tolerance=tol)
    coords = _written_rod_atoms(found, species, xyz, period, tol)
    if coords is None:
        return not_used(ROD_NO_PROOF.format(tol=lg.MERGE_TOLERANCE))
    moves = _rod_move_in_words(found, period)
    if not moves:
        return RodChoice(found.number, tuple(found.unique), coords, [head(found) + ROD_IN_PLACE], None)
    axes = lg.rod_axes_in_words(found.number)
    text = head(found) + ROD_MOVED.format(moves=", ".join(moves + ([axes] if axes else [])))
    return RodChoice(found.number, tuple(found.unique), coords, [text, POINT_AXES_NOTE], None)


def layer_deck_check(cif_data, layer_group, tolerance=1e-5, named=True):
    """(refusal, warning) for a SLAB deck in ``layer_group`` (above 1) of the slab whose every atom is
    ``cif_data["cell_atoms"]``; (None, None) when the slab is that group on CRYSTAL's axes, or when no
    full atom set was handed over.

    Refused: the slab is another layer group; it is turned or shifted in the plane against the group's
    operators as CRYSTAL applies them; a group that reverses z has its plane off z = 0 and 1/2 of the
    cell (slab_cartesian_z measures z from one of the two). Never refused, only warned about: a group
    whose axes CRYSTAL has not shown (not in LAYER_SETTING_PROVED) and a spglib without layer groups."""
    cell = cif_data.get("cell_atoms")
    if not cell or int(layer_group) == 1 or not SPGLIB_AVAILABLE:
        return None, None
    from mace.utils import setting
    from .d12_constants import LAYER_GROUP_ROWS
    n = int(layer_group)
    if setting._layer_finder() is None:
        return None, (LAYER_NOT_CHECKED.format(n=n, why="this spglib has no layer groups") if named else None)
    tol = float(tolerance)
    found = setting.layer_setting_of(_cell_rows(cif_data), cell[1], cell[0], tol, group=n)
    if found is None:
        return None, (LAYER_NOT_CHECKED.format(n=n, why="spglib found no layer group") if named else None)
    z_ok = found.z_ok or n in LAYER_GROUPS_POLAR_IN_Z      # a group that keeps the sign of z has no plane to sit on
    if found.number_crystal != n:
        # a subgroup of the slab's group on the right axes may still be the slab (every operator CRYSTAL
        # applies is one of the slab's): layer_subgroup_refusal decides with the atoms the deck lists
        if not (found.proved and found.in_plane_standard and z_ok):
            return _layer_other_group(n, found, tol, named), None
        return None, None
    if not found.proved:
        return None, LAYER_NOT_CHECKED.format(n=n, why="CRYSTAL's axes for this group are not in MACE's table")
    symbol = LAYER_GROUP_ROWS[n - 1][1]
    if not found.in_plane_standard:
        if found.matrix is None:
            return LAYER_OFF_AXES.format(n=n, symbol=symbol), None
        text = LAYER_SHIFTED if setting._is_identity(found.matrix) else LAYER_TURNED
        return text.format(n=n, symbol=symbol, change=setting.change_text(found.matrix, found.shift)), None
    if not z_ok:
        return LAYER_OFF_PLANE.format(n=n, z=found.z_shift), None
    return None, None


#: a slab whose space group maps to a layer group that fixes z (create_d12_file), with its atoms off that
#: group's origin as CRYSTAL reads it: written in layer group 1 with every atom of the cell, with this line
#: (asked on the custom path of the questions instead)
LAYER_GROUP1_NOTE = ("Note: {deck}: written in layer group 1 (its atoms are off layer group {n}'s origin); "
                     "--layer-group N sets the group.")
LAYER_GROUP1_OFF = "{deck}: its atoms are off layer group {n}'s origin as CRYSTAL reads it."
LAYER_GROUP1_DECLINED = "{deck} was not written; --layer-group N sets the group."


def layer_origin_fault(cif_data, layer_group, tolerance=1e-5):
    """Where every atom of a slab (``cif_data["cell_atoms"]``) is against ``layer_group`` as CRYSTAL reads it:
    "on" when the slab is that group on its axes and origin (layer_deck_check finds nothing), "off" when it is
    that group shifted against the origin in the plane or with its layer off z = 0 and 1/2 (layer_deck_check's
    LAYER_SHIFTED and LAYER_OFF_PLANE), else None: not checked (no atoms, no layer groups in spglib, a group
    whose axes in CRYSTAL are not in MACE's table) or another group or axes."""
    cell = cif_data.get("cell_atoms")
    if not cell or not SPGLIB_AVAILABLE:
        return None
    from mace.utils import setting
    if setting._layer_finder() is None:
        return None
    n = int(layer_group)
    found = setting.layer_setting_of(_cell_rows(cif_data), cell[1], cell[0], float(tolerance), group=n)
    if found is None or found.number_crystal != n or not found.proved:
        return None
    z_ok = found.z_ok or n in LAYER_GROUPS_POLAR_IN_Z
    if found.in_plane_standard:
        return "on" if z_ok else "off"
    if found.matrix is not None and setting._is_identity(found.matrix):
        return "off"
    return None


#: a hand-off slab moved onto its layer group's origin (layer_origin_move): the move in the CIF cell's own axes
LAYER_MOVED = ("Layer group {n} ({symbol}): the slab was moved onto the group's origin as CRYSTAL reads it, by "
               "({change}) of this cell's own axes a and b ({dx:.4f}, {dy:.4f}, 0 Å): a rigid move, the same slab")


def layer_origin_move(cif_data, layer_group, tolerance=1e-5):
    """(cif_data with every atom moved, the in-plane shift) when the slab is ``layer_group`` on CRYSTAL's axes but
    shifted against its origin (layer_deck_check's LAYER_SHIFTED: mace.utils.setting.layer_setting_of finds the
    move x' = x + p with no change of axes and no move along z), else None. The listed atoms take the same shift:
    CRYSTAL's operators are the CIF's moved by p, so they build the moved slab."""
    cell = cif_data.get("cell_atoms")
    if not cell or int(layer_group) == 1 or not SPGLIB_AVAILABLE:
        return None
    from mace.utils import setting
    if setting._layer_finder() is None:
        return None
    found = setting.layer_setting_of(_cell_rows(cif_data), cell[1], cell[0], float(tolerance), group=int(layer_group))
    if (found is None or found.number_crystal != int(layer_group) or not found.proved or found.in_plane_standard
            or found.matrix is None or not setting._is_identity(found.matrix)
            or not (found.z_ok or int(layer_group) in LAYER_GROUPS_POLAR_IN_Z)):
        return None
    shift = [float(found.shift[0]) % 1.0, float(found.shift[1]) % 1.0, 0.0]
    atoms = [[(q[0] + shift[0]) % 1.0, (q[1] + shift[1]) % 1.0, q[2]] for q in cell[1]]
    return dict(cif_data, cell_atoms=(list(cell[0]), atoms)), shift


def moved_layer_line(cif_data, layer_group, shift):
    """LAYER_MOVED for ``shift`` (fractions of a and b), with the move in Å in the cell's frame (a along x)."""
    import numpy as np
    from mace.utils import setting
    from .d12_constants import LAYER_GROUP_ROWS
    rows = np.asarray(_cell_rows(cif_data), float)
    dx, dy = (np.asarray(shift, float) @ rows)[:2]
    change = ", ".join(setting._fraction(v) for v in shift[:2]) + ", 0"
    return LAYER_MOVED.format(n=int(layer_group), symbol=LAYER_GROUP_ROWS[int(layer_group) - 1][1],
                              change=change, dx=float(dx), dy=float(dy))


def _layer_other_group(n, found, tol, named=True):
    return LAYER_OTHER_GROUP.format(named=n, how="named" if named else "taken from the space group",
                                    found=found.number_crystal, symbol=found.symbol, tol=tol)


def layer_subgroup_refusal(cif_data, layer_group, atomic_numbers, positions, tolerance=1e-5, named=True):
    """For a SLAB deck in a layer group that is a subgroup of the slab's own (layer_deck_check let it
    pass: its operators are the slab's): LAYER_OTHER_GROUP unless the atoms the deck lists, expanded by
    the operators CRYSTAL applies for the group, are every atom of the slab. A file that lists the
    subgroup's operators hands over that group's unit and passes; the unit of the higher group has too
    few atoms unless they all sit on the extra symmetry elements. None in every other case."""
    cell = cif_data.get("cell_atoms")
    if not cell or int(layer_group) == 1 or not SPGLIB_AVAILABLE:
        return None
    from mace.utils import setting
    n, tol = int(layer_group), float(tolerance)
    if setting._layer_finder() is None or n not in setting.LAYER_SETTING_PROVED:
        return None
    lattice = _cell_rows(cif_data)
    found = setting.layer_setting_of(lattice, cell[1], cell[0], tol, group=n)
    if found is None or found.number_crystal == n:
        return None
    if setting.expansion_matches(lattice, np.array(positions, dtype=float).reshape(-1, 3),
                                 [int(z) for z in atomic_numbers], setting.operators(setting.LAYER_SETTING_PROVED[n]),
                                 np.array(cell[1], dtype=float).reshape(-1, 3), [int(z) for z in cell[0]],
                                 max(tol, SLAB_SAME_ATOM_TOL_ANG)):
        return None
    return _layer_other_group(n, found, tol, named)


def polymer_yz_about_origin(positions, b, c):
    """[(y, z)] in Angstrom for fractional positions: the image of every atom nearest to the line
    y = z = 0, where a rod group above 1 has its axis (y = -0.03 b is -0.03 b, not 0.97 b)."""
    return [((float(p[1]) - round(float(p[1]))) * b, (float(p[2]) - round(float(p[2]))) * c) for p in positions]


def rod_deck_refusal(cif_data, tolerance=1e-5):
    """ROD_OFF_AXIS when the chain of a POLYMER deck in a named rod group above 1 does not have its axis on
    the cell origin, else None (also when no full atom set was handed over: nothing to check with).

    Two proofs. The operators (the CIF's own when it lists more than the identity, else spglib's for the
    cell) that keep the direction of x must map the line y = z = 0 onto itself. And the chain, every atom
    taken as the image nearest to that line, must be in one piece: a chain about y = z = 1/2 passes the
    first (its axis maps the origin onto a lattice point) and is cut in four by the second."""
    cell = cif_data.get("cell_atoms")
    if not cell:
        return None
    from mace.utils import setting
    ops = cif_data.get("cif_symops")
    if not ops or len(ops) < 2:
        ops = None
        if SPGLIB_AVAILABLE:
            try:
                sym = spglib.get_symmetry((_cell_rows(cif_data), cell[1], cell[0]), symprec=float(tolerance))
                ops = list(zip(sym["rotations"], sym["translations"])) if sym else None
            except setting.spglib_errors():     # no operators found (None from spglib up to 2.6)
                ops = None
    if ops and not setting.rod_axis_on_origin(ops):
        return ROD_OFF_AXIS
    from ase.data import covalent_radii
    from mace.core.whole import whole
    a, b, c = float(cif_data["a"]), float(cif_data["b"]), float(cif_data["c"])
    yz = polymer_yz_about_origin(cell[1], b, c)
    cart = [[float(p[0]) * a, y, z] for p, (y, z) in zip(cell[1], yz)]
    got = whole([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]], cart, (True, False, False),
                [float(covalent_radii[int(z)]) for z in cell[0]], rejoin="nearest")
    return None if got.positions is cart else ROD_OFF_AXIS


def periodic_fraction_text(value):
    """A fractional coordinate along a periodic axis as a deck writes it, ten
    decimals. A value that prints as 1.0000000000 or -0.0000000000 is the same
    position as 0 and is written 0.0000000000: which of the three a value a
    few ulps from 0 or 1 prints as depends on the CPU's floating-point
    arithmetic (an atom at x = -6e-17 in the CIF gave 1.0000000000 on AMD and
    0.0000000000 on Intel). Every other value is written as before."""
    text = f"{float(value):.10f}"
    return "0.0000000000" if text in ("1.0000000000", "-0.0000000000") else text


def slab_cartesian_z(z_fractions, c, z_reversing):
    """SLAB z records (Angstrom) for fractional z in a cell of height c.

    The layer is kept in one piece: the largest empty stretch of the periodic
    z axis is the vacuum, and every atom is placed on the layer's side of it,
    so a layer straddling z = 0/1 is not cut in two. The whole layer is then
    moved by one common offset, never atom by atom, so every z distance within
    it is the cell's own (minimum-image) distance.

    Under a layer group with a z-reversing operation, z is measured from that
    operation's plane (manual page 21), which in the cell sits at fractional
    z = 0 or 1/2 - whichever the layer is centered on. The atoms given may be
    only the asymmetric unit, so their mirror images -z are included when
    locating the layer. Without such an operation the origin is free and the
    layer keeps its c * z height, shifted only by a whole cell when it
    straddles the boundary; z values outside [0, 1) are then not treated as
    fractions of a periodic cell and are written as c * z unchanged.
    """
    raw = np.asarray(z_fractions, dtype=float)
    if len(raw) == 0:
        return []
    if not z_reversing and not np.all((raw >= 0.0) & (raw < 1.0)):
        return [float(v) for v in raw * c]
    z = np.mod(raw, 1.0)
    points = np.sort(np.concatenate([z, np.mod(-z, 1.0)]) if z_reversing else z)
    gaps = np.diff(np.append(points, points[0] + 1.0))
    k = int(np.argmax(gaps))
    if k == len(points) - 1:
        start, end = points[0], points[-1]
    else:
        start, end = points[k + 1], points[k] + 1.0
    unwrapped = z + (z < start - 1e-6)
    middle = 0.5 * (start + end)
    origin = np.round(2.0 * middle) / 2.0 if z_reversing else np.floor(middle)
    return [float(v) for v in (unwrapped - origin) * c]


def low_dim_whole_cartesian(atomic_numbers, positions, lengths, dimensionality,
                            rejoin="touching", contact_pad=None):
    """The Cartesian positions (Angstrom) of a MOLECULE deck, or the y and z of a
    rod group 1 POLYMER deck, as the writer places them (fraction x a, b, c),
    made whole on the non-periodic axes (mace.core.whole, the rule above): a
    molecule or chain that crosses the CIF cell boundary moves by whole cells
    and is not cut in two, together with what touches it across that boundary;
    one that is whole keeps the writer's own values, and atoms that touch
    nothing across a cell face keep them too (rejoin "touching"; "nearest"
    always joins the two sides, "off" moves nothing; contact_pad is the margin
    in Angstrom over the two covalent radii). Said in one line each: the atoms
    moved, the sides too far apart to join, and an axis with no gap wider than
    a bond, which is written as given.
    """
    from ase.data import covalent_radii
    from mace.core.whole import CONTACT_PAD, whole
    a, b, c = lengths
    cart = [[p[0] * a, p[1] * b, p[2] * c] for p in positions]
    got = whole([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]], cart,
                (dimensionality == "POLYMER", False, False),
                [float(covalent_radii[int(z)]) for z in atomic_numbers],
                rejoin=rejoin, contact_pad=CONTACT_PAD if contact_pad is None else contact_pad)
    for text in (got.joined, got.far, got.note):
        for line in (text or "").splitlines():
            ui.print(line)
    return got.positions


def charge_options_requested(options):
    """True when an options dict asks for a charged system (ion_charges.py)."""
    return bool(options.get("ion_charges") not in (None, "", "none")
                or options.get("net_charge") is not None or options.get("site_states"))


def plan_deck_charges(options, dimensionality, atomic_numbers, symbols, positions, cell_params,
                      spacegroup, layer_group, rod_group, slabcut, is_spin_polarized, interactive):
    """The charge set-up (ion_charges.plan_charge_setup) for the deck being written.

    Raises ion_charges.IonChargeError with the reason when it cannot be
    written. Coordinates are built exactly as the deck writes them.
    """
    from . import ion_charges as ic

    if slabcut is not None:
        raise ic.IonChargeError("charge options are not used with SLABCUT: CRYSTAL builds the "
                                "slab, so its atoms are not known here")
    a, b, c, alpha, beta, gamma = cell_params
    basis_type = options["basis_set_type"]
    method = options["method"]
    hf_method = options.get("hf_method", "RHF")
    z_labels = [z + 200 if basis_type == "EXTERNAL" and z in ECP_ELEMENTS_EXTERNAL else z
                for z in atomic_numbers]
    cell, periodic, symmetric = None, (), False
    if dimensionality == "MOLECULE":
        xyz = [(p[0] * a, p[1] * b, p[2] * c) for p in positions]
    elif dimensionality == "CRYSTAL":
        symmetric = spacegroup != 1
        cell = ic.frag.cell_matrix(a, b, c, alpha, beta, gamma)
        xyz = [tuple(sum(p[d] * cell[d][k] for d in range(3)) for k in range(3)) for p in positions]
        periodic = (0, 1, 2)
    elif dimensionality == "SLAB":
        symmetric = layer_group != 1
        m = ic.frag.cell_matrix(a, b, c, alpha, beta, gamma)
        cell = [m[0], m[1], (0.0, 0.0, 500.0)]
        zs = slab_cartesian_z([p[2] for p in positions], c,
                              z_reversing=layer_group not in LAYER_GROUPS_POLAR_IN_Z)
        xyz = [(p[0] * m[0][0] + p[1] * m[1][0], p[0] * m[0][1] + p[1] * m[1][1], z)
               for p, z in zip(positions, zs)]
        periodic = (0, 1)
    else:  # POLYMER
        symmetric = rod_group != 1
        cell = [(a, 0.0, 0.0), (0.0, 500.0, 0.0), (0.0, 0.0, 500.0)]
        xyz = [(p[0] * a, p[1] * b, p[2] * c) for p in positions]
        periodic = (0,)
    if symmetric and (options.get("ion_charges") or options.get("site_states")):
        raise ic.IonChargeError(f"the structure keeps its symmetry: {ic.SYMMETRIC_AUTO_MESSAGE} "
                                "(symmetry handling P1)")
    if basis_type == "INTERNAL" or (method == "HF" and hf_method in ("HF3C", "HFSOL3C")):
        basis = ic.BasisInfo(internal=options["basis_set"])
    else:
        text = "".join(read_basis_file(options["basis_set"], z, "EXTERNAL")
                       for z in sorted(set(atomic_numbers)))
        basis = ic.BasisInfo(blocks=ic.parse_basis_blocks(text + "99 0\n"))
    return ic.plan_charge_setup(
        symbols, z_labels, xyz, cell=cell, periodic_dirs=periodic, symmetric=symmetric,
        basis=basis,
        method=ic.MethodInfo(method=method, hf_method=hf_method, spin=bool(is_spin_polarized),
                             functional=str((options.get("method_modifications") or {}).get("functional")
                                            or options.get("dft_functional") or "")),
        ion_charges=options.get("ion_charges"), net_charge=options.get("net_charge"),
        site_states=ic.parse_site_states(options.get("site_states")),
        chemod=options.get("chemod") or "auto",
        fragment_bond_scale=options.get("fragment_bond_scale") or 1.15,
        spinlock=options.get("spinlock") or None, spinlock_cycles=options.get("spinlock_cycles"),
        interactive=interactive, electron_count_known=not symmetric)


#: the BIPOSIZE/EXCHSIZE the "Modify memory settings" questions offer, and the size the writer gives both
#: records above 5 atoms when none is set (d12_writer.write_scf_section)
MEMORY_SIZE_DEFAULT = 110000000


def scf_answers(scf, num_atoms):
    """The write_scf_section arguments of the advanced SCF answers in ``scf`` (scf_settings: the custom
    route's questions or an options file): LEVSHIFT [ISHIFT, ILOCK], HISTDIIS (None: no record),
    BIPOSIZE/EXCHSIZE and scf_direct. A key the settings do not hold keeps the writer's default, so a
    deck nobody answered for is the deck written before. The memory sizes are passed only when one
    differs from the 110000000 the questions offer (the "use these default advanced settings" answer and
    saved options files record both at 110000000; above 5 atoms the writer writes exactly that, at or
    below 5 none); a size not given is then the default above 5 atoms."""
    out = {}
    lev = scf.get("levshift")
    if isinstance(lev, (list, tuple)) and len(lev) >= 2:
        out["levshift"] = (int(lev[0]), int(lev[1]))
    if "histdiis" in scf:
        out["histdiis"] = int(scf["histdiis"]) if scf["histdiis"] else None
    sizes = {k: int(scf[k]) for k in ("biposize", "exchsize") if scf.get(k) is not None}
    if any(v != MEMORY_SIZE_DEFAULT for v in sizes.values()):
        if num_atoms > 5:
            for k in ("biposize", "exchsize"):
                sizes.setdefault(k, MEMORY_SIZE_DEFAULT)
        out.update(sizes)
    if "scf_direct" in scf:
        out["scf_direct"] = bool(scf["scf_direct"])
    return out


def create_d12_file(cif_data, output_file, options, interactive=None, ask_group1=False):
    """
    Create a D12 input file for CRYSTAL23 from CIF data

    Args:
        cif_data (dict): Parsed CIF data
        output_file (str): Output file path
        options (dict): Calculation options
        interactive (bool, optional): may the user be asked (default: only
            when stdin is a terminal)
        ask_group1 (bool, optional): the settings were answered on the
            custom path: a slab off its layer group's origin is written in
            layer group 1 only when the user says yes (else with a note)

    Returns:
        bool: True if the D12 file was written, False if creation was refused
    """
    # Extract CIF data
    a = cif_data["a"]
    b = cif_data["b"]
    c = cif_data["c"]
    alpha = cif_data["alpha"]
    beta = cif_data["beta"]
    gamma = cif_data["gamma"]
    spacegroup = cif_data["spacegroup"]
    atomic_numbers = cif_data["atomic_numbers"]
    symbols = cif_data["symbols"]
    positions = cif_data["positions"]

    # Check basis set compatibility. A basis record CRYSTAL could not read
    # (basis_file_check) is refused here, before anything is asked.
    try:
        is_compatible, missing_elements = check_basis_set_compatibility(
            options["basis_set"], atomic_numbers, options["basis_set_type"]
        )
    except BasisFileError as exc:
        ui.err(f"Not writing {os.path.basename(output_file)}: {exc}")
        return False

    if not is_compatible:
        # CRYSTAL rejects a deck with no basis for one of its elements, so it
        # is never written - there is no "continue anyway?". Nothing is on
        # disk yet (the deck is only opened further down), so the refusal
        # just has to be reported and the caller told.
        label = (basis_family_name(options["basis_set"])
                 if options["basis_set_type"] == "EXTERNAL" else options["basis_set"])
        missing = ", ".join(f"{ATOMIC_NUMBER_TO_SYMBOL.get(z, z)} (Z={z})" for z in missing_elements)
        ui.err(f"Not writing {os.path.basename(output_file)}: the basis set '{label}' "
               f"has no basis for {missing}.")
        return False

    # Extract options
    dimensionality = options["dimensionality"]
    calculation_type = options["calculation_type"]
    optimization_type = options.get("optimization_type", None)
    optimization_settings = options.get("optimization_settings", DEFAULT_OPT_SETTINGS)
    # Handle frequency settings - check for nested structure from JSON files
    freq_settings = options.get(
        "frequency_settings", options.get("freq_settings", DEFAULT_FREQ_SETTINGS)
    )

    # If freq_settings has a nested "freq_settings" key (from older JSON files), use the nested one
    if isinstance(freq_settings, dict) and "freq_settings" in freq_settings:
        # Extract the actual settings from the nested structure
        nested_settings = freq_settings["freq_settings"]
        # Preserve any top-level keys like tolerances
        for key in freq_settings:
            if key != "freq_settings" and key not in nested_settings:
                nested_settings[key] = freq_settings[key]
        freq_settings = nested_settings

    if calculation_type == "FREQ":
        freq_settings = gamma_only_phonon_dos(dimensionality, freq_settings)
        refusal = phonon_dispersion_refusal(dimensionality, freq_settings)
        if refusal:
            ui.err(f"Not writing {os.path.basename(output_file)}: {refusal}")
            return False

    basis_set_type = options["basis_set_type"]
    basis_set = options["basis_set"]
    method = options["method"]
    is_spin_polarized = options["is_spin_polarized"]
    tolerances = options["tolerances"]
    scf_method = options["scf_method"]
    scf_maxcycle = options.get("scf_maxcycle", 800)
    fmixing = options.get("fmixing", 30)
    use_smearing = options.get("use_smearing", False)
    smearing_width = options.get("smearing_width", 0.01)

    # Determine crystal settings
    trigonal_setting = cif_data.get("trigonal_setting", None)
    origin_setting = options.get("origin_setting", "AUTO")

    # Determine space group origin settings
    origin_directive = "0 0 0"  # Default value

    # Handle space groups with multiple origin choices
    if spacegroup in MULTI_ORIGIN_SPACEGROUPS:
        spg_info = MULTI_ORIGIN_SPACEGROUPS[spacegroup]

        # Handle origin setting
        if origin_setting == "STANDARD":
            origin_directive = spg_info["crystal_code"]
            ui.print(
                f"Using standard origin setting ({spg_info['default']}) for space group {spacegroup} ({spg_info['name']})"
            )
            ui.print(f"CRYSTAL directive: {origin_directive}")

        elif origin_setting == "ALTERNATE" and "alt_crystal_code" in spg_info:
            origin_directive = spg_info["alt_crystal_code"]
            ui.print(
                f"Using alternate origin setting ({spg_info['alt']}) for space group {spacegroup} ({spg_info['name']})"
            )
            ui.print(f"CRYSTAL directive: {origin_directive}")

        elif origin_setting == "AUTO":
            # The origin the coordinates use: read from the CIF by parse_cif
            # (operators, tags or atoms - resolve_cif_origin), the same one
            # the P1 expansion and the GUI viewer use. Without it (data not
            # from parse_cif) Fd-3m is read from its atoms, the rest as 2.
            choice = deck_origin_choice(spacegroup, positions, origin_setting,
                                        cif_data.get("cif_origin_choice"))
            if choice == 1:
                origin_directive = spg_info["alt_crystal_code"]
                ui.print(
                    f"Origin choice 1 ({spg_info['alt']}) for space group {spacegroup} "
                    f"({spg_info['name']}): CRYSTAL directive {origin_directive} (IFSO 1)"
                )
            else:
                origin_directive = spg_info["crystal_code"]
                ui.print(
                    f"Origin choice 2 ({spg_info['default']}) for space group {spacegroup} "
                    f"({spg_info['name']}): CRYSTAL directive {origin_directive}"
                )

    # Handle trigonal space groups for rhombohedral axes directive
    use_rhombohedral_axes = False
    if is_trigonal(spacegroup):
        trigonal_axes = options.get("trigonal_axes", "AUTO")
        if trigonal_axes == "RHOMBOHEDRAL_AXES":
            use_rhombohedral_axes = True
            ui.print(
                f"Using rhombohedral axes (0 1 0) for trigonal space group {spacegroup}"
            )
        elif trigonal_axes == "AUTO":
            # Try to detect from CIF
            trigonal_setting = detect_trigonal_setting(cif_data)
            if trigonal_setting == "rhombohedral_axes":
                use_rhombohedral_axes = True
                ui.print(
                    f"Detected rhombohedral axes setting for space group {spacegroup}"
                )

    # Resolve the layer group (SLAB) / rod group (POLYMER)
    # ---------------------------------------------------
    # The record after SLAB is a LAYER group (IGR 1-80, Appendix A.2) and the
    # record after POLYMER a ROD group (IGR 1-99, Appendix A.3). Writing the 3D
    # space-group number there is wrong in both cases, and the two fail
    # differently: for a SLAB anything above 80 is out of range (a hexagonal
    # slab wrote 191 and CRYSTAL aborted before producing any output at all, so
    # even the fort.87-based error classification saw nothing), while for a
    # POLYMER a wrong number is usually still inside 1-99, so it is accepted
    # and silently builds a different chain.
    #
    # The appendices settle the reverse lookup only for a space group that
    # appears on exactly ONE row and is printed there WITHOUT parentheses. A
    # parenthesized number means the operators are not in the International
    # Tables first setting; several rows for the same number mean several
    # orientations of the same group type, which the number cannot tell apart
    # (A.2 has C2v^1 as both Pmm2, N = 25, and P2mm, N = (25)).
    #
    # Even that is only a NECESSARY condition, because this code does not put
    # the cell into the first setting: the symmetry step asks spglib for the
    # group NUMBER only (verify_and_reduce_to_asymmetric_unit reads
    # dataset["number"] and dataset["equivalent_atoms"]) and then keeps the
    # CIF's own cell with a subset of its own positions - transformation_matrix
    # and std_lattice are never applied. A standard number can therefore arrive
    # with the cell in a non-standard setting, which is why the lattice-class
    # cross-check below is a refusal for an automatically mapped group. When
    # the caller named the group it is downgraded to a warning: naming the
    # group asserts the group, and a relaxed cell a few hundredths of a degree
    # outside the tolerance would otherwise have no route through at all.
    #
    # The automatic map is additionally restricted to groups for which the
    # NON-PERIODIC coordinate has a free origin (LAYER_GROUPS_POLAR_IN_Z,
    # ROD_GROUPS_FREE_OF_AXIS_OPERATIONS). A SLAB z and a POLYMER y/z are
    # Cartesian distances from the group's own origin (manual L1021-1022),
    # while the loops below write positions[i][2] * c and positions[i][1] * b
    # straight from fractional coordinates - which lands the slab in [0, c) and
    # the chain at roughly (b/2, c/2). For a group with a z-reversing operation
    # or an operation about the rod axis that offset is load-bearing and cannot
    # be recovered from the coordinates (an asymmetric unit legitimately sits
    # on one side of the mirror), so those groups are only written when the
    # caller names them and thereby asserts the origin as well.
    # What a MOLECULE or POLYMER deck joins across a cell face (low_dim_whole_cartesian):
    # options["rejoin"] and options["rejoin_margin"], else MACE_REJOIN and
    # MACE_REJOIN_MARGIN, else the folder file's [setup] keys, else "touching" and
    # 2.5 Angstrom. Checked here, before the file is opened.
    from mace.utils.folder_settings import rejoin_setting
    try:
        rejoin, rejoin_margin = rejoin_setting(options.get("rejoin"), options.get("rejoin_margin"))
    except ValueError as exc:
        ui.err(f"Aborting D12 file creation: {exc}")
        return False
    layer_group = None
    rod_group = None
    rod_yz = None
    rod_found_xyz = None
    if dimensionality in ("SLAB", "POLYMER"):
        is_slab = dimensionality == "SLAB"
        key = "layer_group" if is_slab else "rod_group"
        appendix = "A.2" if is_slab else "A.3"
        flag = "--layer-group N" if is_slab else "--rod-group N"
        upper = 80 if is_slab else 99
        group = options.get(key, None)
        explicit = group is not None
        chain, chain_whole = None, None
        said_before = []     # why the deck is written as before: printed once the deck is not refused below
        if not is_slab and freq_rod_group_of(options)[1]:
            # a bad freq_rod_group value is refused before any line about the chain (F456-214)
            ui.err(f"Aborting D12 file creation: {freq_rod_group_of(options)[1]}")
            return False
        if not explicit and not is_slab:
            # the rod group MACE finds on every atom of the cell (chain_rod_group); a group above 1 is
            # written instead of the space group's map below
            chain, chain_whole = _chain_choice(cif_data, options, atomic_numbers, symbols, positions,
                                               (a, b, c), basis_set_type == "EXTERNAL", rejoin, rejoin_margin)
            if chain is not None and chain.refusal:
                ui.err(f"Aborting D12 file creation: {chain.refusal}")
                return False
            if chain is not None and chain.number == 1:
                said_before = list(chain.lines)
        if explicit:
            # Explicit request. Validate here, before the file is opened:
            # generate_unit_cell_line raises on an out-of-range layer group and
            # would leave a truncated deck on disk, and the POLYMER branch does
            # not range-check at all.
            try:
                # bool is a subclass of int, so True would otherwise sail
                # through as group 1 and silently write a P1 deck.
                group = None if isinstance(group, bool) else int(group)
            except (TypeError, ValueError):
                group = None
            if group is None or not 1 <= group <= upper:
                ui.err(
                    f"Aborting D12 file creation: {'layer' if is_slab else 'rod'} group "
                    f"{options[key]!r} is not a {dimensionality} group number "
                    f"(1-{upper}, manual Appendix {appendix})."
                )
                return False
        elif chain is not None and chain.number != 1:
            group = chain.number
        else:
            table = (
                LAYER_GROUP_FROM_SPACEGROUP if is_slab else ROD_GROUP_FROM_SPACEGROUP
            )
            free_origin = (
                LAYER_GROUPS_POLAR_IN_Z
                if is_slab
                else ROD_GROUPS_FREE_OF_AXIS_OPERATIONS
            )
            candidates = (
                LAYER_GROUP_CANDIDATES if is_slab else ROD_GROUP_CANDIDATES
            ).get(spacegroup, ())
            group = table.get(spacegroup, None)
            if group is None:
                if len(candidates) > 1:
                    # Same group type, different orientations of the operators.
                    why = (
                        f"the appendix lists {len(candidates)} of them for it "
                        "(IGR "
                        + ", ".join(str(g) for g in candidates)
                        + "), which differ only in the orientation of the "
                        "symmetry operators, and a space group number cannot "
                        "tell them apart"
                    )
                elif candidates:
                    why = (
                        "the appendix prints its number only in parentheses, "
                        "so the operators are not in the International Tables "
                        "first setting and the mapping is ambiguous"
                    )
                else:
                    why = "the appendix does not list it"
                ui.err(
                    f"Aborting D12 file creation: space group {spacegroup} has "
                    f"no unambiguous {dimensionality} group in manual Appendix "
                    f"{appendix} - {why}. Give {flag} if "
                    f"you know the right one, or write the structure in P1"
                    + (
                        ", or cut the slab from the 3D cell with SLABCUT in "
                        "the options file (two runs: a probe run to number "
                        "the layers, then the real one)"
                        if is_slab
                        else ""
                    )
                    + "."
                )
                return False
            # A layer group that fixes z: the slab is written in it when every atom of the cell is on the
            # group's axes and origin as CRYSTAL reads it (layer_origin_fault), and in layer group 1 with
            # every atom when it is the group off that origin; refused when that cannot be checked. A group
            # that keeps z free has only its in-plane origin to be off: it takes layer group 1 the same way
            fault = (layer_origin_fault(cif_data, group, options.get("symmetry_tolerance", 1e-5))
                     if is_slab else None)
            if group not in free_origin and fault is None:
                nonperiodic = "z" if is_slab else "y and z"
                by_hand = (
                    "cut the slab from the 3D cell with SLABCUT in the "
                    "options file instead (two runs: a probe run to number the "
                    "layers, then the real one), or "
                    if is_slab
                    else ""
                )
                ui.err(
                    f"Aborting D12 file creation: space group {spacegroup} maps "
                    f"to {dimensionality} group {group} (manual Appendix "
                    f"{appendix}), which has symmetry operations that fix the "
                    f"origin of the non-periodic coordinate{'s' if not is_slab else ''} "
                    f"({nonperiodic}, Cartesian in a {dimensionality} deck - "
                    f"manual {'L1021-1022' if is_slab else 'L1019-1020'}). "
                    f"CRYSTAL generates the rest of the "
                    f"structure from that origin, and this converter derives "
                    f"{nonperiodic} from fractional coordinates whose origin is "
                    f"the cell corner, not the symmetry element - so the deck "
                    f"would describe a different system. Give {flag} "
                    f"once the structure is placed on the symmetry "
                    f"element, {by_hand}write the structure in P1."
                )
                return False
            if fault == "off":
                deck = os.path.basename(output_file)
                if ask_group1 and interactive:
                    ui.print(LAYER_GROUP1_OFF.format(deck=deck, n=group))
                    try:
                        keep = yes_no_prompt("Write it in layer group 1 (every atom)?", "yes")
                    except EOFError:
                        # piped answers ran out: the unattended choice, as --batch takes it
                        keep = None
                    if keep is False:
                        ui.err(f"Aborting D12 file creation: {LAYER_GROUP1_DECLINED.format(deck=deck)}")
                        return False
                    if keep is None:
                        ui.print(LAYER_GROUP1_NOTE.format(deck=deck, n=group))
                else:
                    ui.print(LAYER_GROUP1_NOTE.format(deck=deck, n=group))
                # every atom of the cell, as a deck with `layer_group: 1` named lists them
                cell = cif_data["cell_atoms"]
                cif_data = dict(cif_data, atomic_numbers=list(cell[0]), positions=[list(p) for p in cell[1]],
                                symbols=list(cif_data.get("cell_symbols") or cif_data["symbols"]))
                atomic_numbers, symbols, positions = (cif_data["atomic_numbers"], cif_data["symbols"],
                                                      cif_data["positions"])
                group = 1
            # The polar check above frees the NON-PERIODIC origin. The IN-PLANE
            # origin is just as load-bearing and is not free: every auto-mapped
            # layer group other than 1 carries a rotation axis along z that
            # CRYSTAL places at the in-plane origin, so a structure whose axis
            # sits anywhere else expands into a different slab - silently,
            # because the deck is syntactically perfect. Before layer groups
            # were resolved at all these space groups failed loudly with an
            # out-of-range group number; without this they would have become
            # quiet corruption instead.
            #
            # spglib's origin_shift is exactly this quantity (the shift from
            # this cell's origin to the ITA standard one) and it is already
            # computed during the symmetry step, so the check is free. Only the
            # in-plane part is examined: z is the polar direction the check
            # above just established is free. The shift is reduced modulo the
            # lattice first - spglib reports e.g. 0.945 for a -0.055 offset.
            # Group 1 is P1 in both appendices: no operations, nothing to place.
            # In practice this is a SLAB check, since POLYMER's auto-map is
            # restricted to rod group 1 anyway.
            if group != 1 and (fault is None or group in free_origin):
                shift = cif_data.get("spglib_origin_shift")
                inplane = None
                if shift is not None:
                    axes = (0, 1) if is_slab else (1, 2)
                    inplane = max(
                        abs(shift[i] - round(shift[i])) for i in axes
                    )
                if inplane is None:
                    ui.err(
                        f"Aborting D12 file creation: cannot verify that the "
                        f"symmetry elements of {dimensionality} group {group} "
                        f"sit on the origin, because spglib did not analyze "
                        f"this structure. Install spglib, give {flag} "
                        f"to assert the group yourself, or write "
                        f"the structure in P1."
                    )
                    return False
                if inplane > LAYER_GROUP_ORIGIN_TOL_FRAC:
                    ui.err(
                        f"Aborting D12 file creation: space group {spacegroup} "
                        f"maps to {dimensionality} group {group}, whose "
                        f"symmetry axis CRYSTAL places at the "
                        f"{'in-plane' if is_slab else 'rod-axis'} origin, but "
                        f"this structure sits {inplane:.4f} (fractional) away "
                        f"from it - spglib reports origin_shift "
                        f"{[round(v, 4) for v in shift]} to reach the standard "
                        f"setting. Expanding the asymmetric unit about the "
                        f"wrong origin builds a different structure, and the "
                        f"deck would run to completion looking correct. Move "
                        f"the structure onto the symmetry element, give "
                        f"{flag} to assert it anyway, or "
                        f"write the structure in P1."
                    )
                    return False
            for line in said_before:
                ui.print(line)
            if group != 1 or fault is None:
                ui.print(
                    f"{dimensionality} group {group} from space group "
                    f"{spacegroup} (manual Appendix {appendix})"
                )

        if is_slab:
            problem = check_layer_group_cell(group, a, b, gamma)
            if problem is not None:
                if explicit:
                    ui.warn(
                        f"Warning: {problem} Writing the deck anyway because "
                        f"the layer group was named - "
                        f"check the CELL printed by CRYSTAL against the input."
                    )
                else:
                    ui.err(f"Aborting D12 file creation: {problem}")
                    return False
            layer_group = group
            # a hand-off slab only shifted in the plane against the group's origin is moved onto it (rigidly)
            moved = (layer_origin_move(cif_data, layer_group, options.get("symmetry_tolerance", 1e-5))
                     if options.get("layer_origin_move") else None)
            refusal, warning = layer_deck_check(moved[0] if moved else cif_data, layer_group,
                                                options.get("symmetry_tolerance", 1e-5), named=explicit)
            if refusal:
                ui.err(f"Aborting D12 file creation: {refusal}")
                return False
            if warning:
                ui.warn(f"Warning: {warning}")
            atomic_numbers, symbols, positions = slab_symmetry_unique_atoms(
                cif_data, layer_group
            )
            if moved:
                cif_data, shift = moved
                positions = [[(p[0] + shift[0]) % 1.0, (p[1] + shift[1]) % 1.0, p[2]] for p in positions]
                ui.print(moved_layer_line(cif_data, layer_group, shift))
            refusal = layer_subgroup_refusal(cif_data, layer_group, atomic_numbers, positions,
                                             options.get("symmetry_tolerance", 1e-5), named=explicit)
            if refusal:
                ui.err(f"Aborting D12 file creation: {refusal}")
                return False
        else:
            rod_group = group
            if chain is not None and chain.number != 1:
                # the unique atoms on CRYSTAL's axes (x a fraction of the cell, y and z in Å); what the
                # whole-chain helper says for a rod group 1 deck is said here
                for text in (chain_whole.joined, chain_whole.far, chain_whole.note):
                    for line in (text or "").splitlines():
                        ui.print(line)
                numbers, labels, unique = chain.unique
                atomic_numbers = [numbers[i] for i in unique]
                symbols = [labels[i] for i in unique]
                positions = [[x, y / b, z / c] for x, y, z in chain.coords]
                rod_found_xyz = chain.coords
                for line in chain.lines:
                    ui.print(line)
            elif rod_group != 1:
                refusal = rod_deck_refusal(cif_data, options.get("symmetry_tolerance", 1e-5))
                if refusal:
                    ui.err(f"Aborting D12 file creation: {refusal}")
                    return False
                rod_yz = polymer_yz_about_origin(positions, b, c)
                # one atom per orbit of the named group, proved to give the chain back, or refused (the records were
                # written as given, and CRYSTAL builds near images as extra atoms: c2/named_rod_noisy.txt)
                numbers, labels, kept, yz, refusal = named_rod_records(
                    cif_data, options, atomic_numbers, symbols, positions, rod_yz, rod_group, (a, b, c),
                    basis_set_type == "EXTERNAL")
                if refusal:
                    ui.err(f"Aborting D12 file creation: {refusal}")
                    return False
                atomic_numbers, symbols, positions, rod_yz = numbers, labels, kept, yz
                ui.print(ROD_FROM_ORIGIN.format(n=rod_group))
            keep, refusal = freq_rod_group_of(options)
            if refusal:
                ui.err(f"Aborting D12 file creation: {refusal}")
                return False
            if rod_group != 1 and str(calculation_type).upper() in ROD_FREQ_TYPES and keep == "KEEP":
                ui.print(rod_freq_kept(rod_group))
            elif rod_group != 1 and str(calculation_type).upper() in ROD_FREQ_TYPES:
                # a frequency deck in rod group 1 by default: every atom, as CRYSTAL would build them
                records =([[x * a, y, z] for x, y, z in rod_found_xyz] if rod_found_xyz is not None else
                           [[p[0] * a, yz[0], yz[1]] for p, yz in zip(positions, rod_yz)])
                said, every = rod_freq_expanded(rod_group, records, a)
                atomic_numbers = [atomic_numbers[k] for k, _ in every]
                symbols = [symbols[k] for k, _ in every]
                rod_found_xyz = [[q[0] / a, q[1], q[2]] for _, q in every]
                positions = [[x, y / b, z / c] for x, y, z in rod_found_xyz]
                rod_group, rod_yz, rejoin = 1, None, "off"      # the atoms are on CRYSTAL's axes already
                ui.print(said)

    # Resolve SLABCUT (opt-in, options["slabcut"])
    # -------------------------------------------
    # The other route to a 2D system: instead of naming a layer group, keep the
    # 3D deck and let CRYSTAL cut the slab. "A two-sided layer group is derived
    # from the 3D symmetry group of the original crystal structure" (SLABCUT
    # note 2, manual L4751-4753), so CRYSTAL picks the layer group and the z
    # origin itself and neither the appendix lookup nor the origin-freedom
    # guard above applies. Absent from options, nothing below runs and the deck
    # is byte-identical to before.
    slabcut = options.get("slabcut", None)
    if slabcut is not None:
        if not isinstance(slabcut, dict):
            ui.err(
                "Aborting D12 file creation: options['slabcut'] must be a "
                "mapping with 'miller' and (unless 'probe') 'isup' and "
                "'nlayers' (manual SLABCUT, page 71)."
            )
            return False
        if dimensionality != "CRYSTAL":
            ui.err(
                f"Aborting D12 file creation: options['slabcut'] cuts a slab "
                f"out of a 3D structure and belongs in the geometry editing "
                f"section of a CRYSTAL deck (manual page 71), but "
                f"dimensionality is {dimensionality}."
            )
            return False
        miller = slabcut.get("miller", None)
        try:
            miller = [
                None if isinstance(v, bool) else int(v) for v in tuple(miller)
            ]
        except (TypeError, ValueError):
            miller = None
        if (
            miller is None
            or len(miller) != 3
            or None in miller
            or not any(miller)
        ):
            ui.err(
                f"Aborting D12 file creation: options['slabcut']['miller'] = "
                f"{slabcut.get('miller')!r} is not three crystallographic "
                f"(Miller) indices of the plane parallel to the surface "
                f"(manual L4729-4731)."
            )
            return False
        slabcut = dict(slabcut, miller=miller)
        if slabcut.get("probe"):
            # ISUP is not knowable before run 1 - "The surface layer ISUP may
            # be found from an analysis of the information printed by the
            # SLABINFO option" (manual L4759-4760) - so a probe deck requires
            # nothing but the Miller indices.
            ui.print(
                f"SLABCUT probe deck for ({miller[0]} {miller[1]} {miller[2]}): "
                f"SLABINFO + TESTGEOM. CRYSTAL stops after the geometry block "
                f"and prints the atomic layers numbered by z; take ISUP from "
                f"that listing and re-run without 'probe'."
            )
        else:
            isup = slabcut.get("isup", None)
            nlayers = slabcut.get("nlayers", None)
            try:
                isup = None if isinstance(isup, bool) else int(isup)
                nlayers = None if isinstance(nlayers, bool) else int(nlayers)
            except (TypeError, ValueError):
                isup = nlayers = None
            if isup is None or nlayers is None or isup < 1 or nlayers < 1:
                ui.err(
                    f"Aborting D12 file creation: options['slabcut'] needs "
                    f"'isup' (label of the surface layer) and 'nlayers' "
                    f"(number of atomic layers), both >= 1 - got "
                    f"{slabcut.get('isup')!r} and {slabcut.get('nlayers')!r}. "
                    f"The manual requires two separate runs (L4763-4771): set "
                    f"'probe': True first to get the layers numbered by "
                    f"SLABINFO, then read ISUP off that listing."
                )
                return False
            slabcut = dict(slabcut, isup=isup, nlayers=nlayers)
            # SLABCUT chooses NEW 2D lattice vectors - "minimal cell area,
            # shortest translation vectors, minimum |cos(gamma)|" (note 4,
            # manual L4755-4758) - which for a general (hkl) are not the bulk
            # a and b. IS3 is forced to 1 by CRYSTAL for a 2D system (manual
            # L1772, L9356), but IS1 and IS2 below are still derived from the
            # 3D cell, and SLABINFO note 5 warns that "The shape of the new
            # cell may be very different, computational parameters must be
            # carefully checked."
            ui.warn(
                f"Warning: SLABCUT ({miller[0]} {miller[1]} {miller[2]}) makes "
                f"CRYSTAL choose new 2D lattice vectors; the SHRINK factors "
                f"below are computed from the 3D cell. Check them against the "
                f"2D cell CRYSTAL prints."
            )

    # A MOLECULE deck: the point group MACE finds, or the one named (molecule_point_group). In a group
    # above 1 the deck lists the unique atoms on CRYSTAL's axes; the whole molecule is found first.
    point_group, point_xyz = 1, None
    if dimensionality == "MOLECULE":
        from ase.data import covalent_radii
        from mace.core.whole import CONTACT_PAD, whole
        joined = whole([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]],
                       [[p[0] * a, p[1] * b, p[2] * c] for p in positions], (False, False, False),
                       [float(covalent_radii[int(z)]) for z in atomic_numbers], rejoin=rejoin,
                       contact_pad=CONTACT_PAD if rejoin_margin is None else rejoin_margin)
        choice = molecule_point_group(
            [z + 200 if basis_set_type == "EXTERNAL" and z in ECP_ELEMENTS_EXTERNAL else z for z in atomic_numbers],
            symbols, joined.positions, options,
            per_atom=(("starting spins",) if cif_data.get("starting_spins") else ())
            + tuple(options.get("single_atom_settings") or ()))
        if choice.refusal:
            ui.err(f"Aborting D12 file creation: {choice.refusal}")
            return False
        if choice.number != 1:
            # what low_dim_whole_cartesian says for a group-1 deck, said here: its call below gets the
            # unique atoms, which it leaves where they are
            for text in (joined.joined, joined.far, joined.note):
                for line in (text or "").splitlines():
                    ui.print(line)
            point_group, point_xyz = choice.number, choice.coords
            atomic_numbers = [atomic_numbers[i] for i in choice.unique]
            symbols = [symbols[i] for i in choice.unique]
            positions = [[x / a, y / b, z / c] for x, y, z in point_xyz]
            rejoin = "off"
        for line in choice.lines:
            ui.print(line)

    # Charged systems (opt-in): plan the records before writing, so an odd
    # electron count can switch on SPIN + SPINLOCK through the writer.
    charge_setup = None
    if charge_options_requested(options):
        from . import ion_charges as ic

        if interactive is None:
            interactive = sys.stdin.isatty()
        try:
            try:
                charge_setup = plan_deck_charges(
                    options, dimensionality, atomic_numbers, symbols, positions,
                    (a, b, c, alpha, beta, gamma), spacegroup, layer_group, rod_group,
                    slabcut, is_spin_polarized, interactive)
            except EOFError:
                # Piped answers ran out: plan as an unattended run would
                charge_setup = plan_deck_charges(
                    options, dimensionality, atomic_numbers, symbols, positions,
                    (a, b, c, alpha, beta, gamma), spacegroup, layer_group, rod_group,
                    slabcut, is_spin_polarized, False)
        except (ic.IonChargeError, BasisFileError) as e:
            ui.err(f"Not writing {os.path.basename(output_file)}: {e}")
            return False
        if charge_setup is not None and charge_setup.spinlock:
            is_spin_polarized = True
            options = dict(options, is_spin_polarized=True, spinlock=charge_setup.spinlock[0],
                           spinlock_cycles=charge_setup.spinlock[1])

    # a piped answer refused on the way here: no deck (Rule B, round 259)
    menu_nav.stop_if_answers_refused()
    # Open output file (renamed into place only once the deck is complete)
    with atomic_deck(output_file) as f:
        if options.get("soc"):
            # Two-component SOC deck: written as usual, then rewritten by
            # soc_ecp.soc_deck before it reaches the file.
            f = SocDeckBuffer(f, options=options)

        # Write title
        print(os.path.basename(output_file).replace(".d12", ""), file=f)

        # Write structure type and space group
        if dimensionality == "CRYSTAL":
            print("CRYSTAL", file=f)

            # Handle specific origin settings for space groups
            if spacegroup in MULTI_ORIGIN_SPACEGROUPS:
                print(origin_directive, file=f)
            # Handle rhombohedral axes for trigonal space groups
            elif is_trigonal(spacegroup) and use_rhombohedral_axes:
                print("0 1 0", file=f)  # Use rhombohedral axes setting
            else:
                print("0 0 0", file=f)  # Default: use standard setting

            print(spacegroup, file=f)

            # Generate and write unit cell line
            cell_params = [a, b, c, alpha, beta, gamma]
            cell_line = generate_unit_cell_line(spacegroup, cell_params, dimensionality)
            print(cell_line, file=f)
        elif dimensionality == "SLAB":
            print("SLAB", file=f)
            print(layer_group, file=f)
            # The minimal set of lattice vectors depends on the layer group's
            # 2D lattice class (manual L999-1002), not on the numbers: layer
            # group 1 is oblique and still takes a, b and gamma, so every
            # existing P1 slab deck is byte-identical.
            cell_params = [a, b, c, alpha, beta, gamma]
            print(
                generate_unit_cell_line(layer_group, cell_params, dimensionality),
                file=f,
            )
        elif dimensionality == "POLYMER":
            print("POLYMER", file=f)
            print(rod_group, file=f)
            cell_params = [a, b, c, alpha, beta, gamma]
            print(
                generate_unit_cell_line(rod_group, cell_params, dimensionality),
                file=f,
            )
        elif dimensionality == "MOLECULE":
            print("MOLECULE", file=f)
            print(str(point_group), file=f)  # 1: C1, every atom; above 1: the unique atoms (molecule_point_group)

        # Write atomic positions
        if dimensionality == "SLAB":
            slab_z = slab_cartesian_z(
                [p[2] for p in positions],
                c,
                z_reversing=layer_group not in LAYER_GROUPS_POLAR_IN_Z,
            )
        whole_xyz = None
        if dimensionality == "MOLECULE" or (dimensionality == "POLYMER" and rod_group == 1):
            whole_xyz = low_dim_whole_cartesian(atomic_numbers, positions, (a, b, c), dimensionality,
                                                rejoin, rejoin_margin)
        print(str(len(atomic_numbers)), file=f)

        for i in range(len(atomic_numbers)):
            atomic_number = atomic_numbers[i]

            # Add 200 to atomic number ONLY if ECP is required for EXTERNAL basis sets
            if basis_set_type == "EXTERNAL" and atomic_number in ECP_ELEMENTS_EXTERNAL:
                atomic_number += 200
            # For internal basis sets, do NOT add 200 - they handle ECP internally

            # Write with different format depending on dimensionality (increased precision)
            if dimensionality == "SLAB":
                # For SLAB: fractional a,b coordinates and Cartesian z coordinate
                z_cart = slab_z[i]
                print(
                    f"{atomic_number} {periodic_fraction_text(positions[i][0])} {periodic_fraction_text(positions[i][1])} {z_cart:.6f} Biso 1.000000 {symbols[i]}",
                    file=f,
                )
            elif dimensionality == "POLYMER":
                # For POLYMER: fractional x, Cartesian y,z coordinates (whole, above)
                if rod_found_xyz is not None:   # the rod group found: CRYSTAL's axes, ten decimals
                    x_frac, y_cart, z_cart = rod_found_xyz[i]
                    print(
                        f"{atomic_number} {periodic_fraction_text(x_frac)} {y_cart:.10f} {z_cart:.10f} Biso 1.000000 {symbols[i]}",
                        file=f,
                    )
                    continue
                if rod_yz is not None:      # a rod group above 1: from the cell origin, where its axis is
                    y_cart, z_cart = rod_yz[i]
                else:
                    y_cart = positions[i][1] * b if whole_xyz is None else whole_xyz[i][1]
                    z_cart = positions[i][2] * c if whole_xyz is None else whole_xyz[i][2]
                print(
                    f"{atomic_number} {periodic_fraction_text(positions[i][0])} {y_cart:.6f} {z_cart:.6f} Biso 1.000000 {symbols[i]}",
                    file=f,
                )
            elif dimensionality == "MOLECULE":
                # For MOLECULE: all Cartesian coordinates (whole, above)
                if point_xyz is not None:   # a point group above 1: CRYSTAL's axes, ten decimals
                    x_cart, y_cart, z_cart = point_xyz[i]
                    print(
                        f"{atomic_number} {x_cart:.10f} {y_cart:.10f} {z_cart:.10f} Biso 1.000000 {symbols[i]}",
                        file=f,
                    )
                    continue
                x_cart, y_cart, z_cart = whole_xyz[i]
                print(
                    f"{atomic_number} {x_cart:.6f} {y_cart:.6f} {z_cart:.6f} Biso 1.000000 {symbols[i]}",
                    file=f,
                )
            else:
                # For CRYSTAL: all fractional coordinates
                print(
                    f"{atomic_number} {periodic_fraction_text(positions[i][0])} {periodic_fraction_text(positions[i][1])} {periodic_fraction_text(positions[i][2])} Biso 1.000000 {symbols[i]}",
                    file=f,
                )

        # Geometry editing: cut a 2D slab out of the 3D cell (manual page 71).
        # The manual's own alpha-Al2O3 (001) example (L30416-30436) puts these
        # records straight after the coordinates, with no END in between:
        # "CRYSTAL / 0 0 0 / 167 / 4.7602 12.9933 / 2 / <2 atoms> / SLABCUT /
        # 0 0 1 / 1 6 / OPTGEOM / ...". The geometry block is still closed
        # further down by BASISSET or END, exactly as before.
        if slabcut is not None:
            h, k, l = slabcut["miller"]
            if slabcut.get("probe"):
                # Run 1 of the two the manual requires: "keyword SLABINFO:
                # Rotation of the 3D cell, to have the z axis perpendicular to
                # the (hkl) place, with numbering of the atomic layers in the
                # rotated reference cell" (L4763-4767). ISUP for run 2 is read
                # off that numbering. TESTGEOM is the manual's own prescription
                # for stopping there: "This information can be obtained by a
                # test run, inserting in the geometry input block the keyword
                # TESTGEOM. Only the geometry input block is processed, then
                # the program stops" (L4759-4762).
                print("SLABINFO", file=f)
                print(f"{h} {k} {l}", file=f)
                print("TESTGEOM", file=f)
            else:
                print("SLABCUT", file=f)
                print(f"{h} {k} {l}", file=f)
                # ISUP and NL share one record (manual L4731-4735).
                print(f"{slabcut['isup']} {slabcut['nlayers']}", file=f)

        # Write calculation-type specific parameters BEFORE basis set
        if calculation_type == "OPT":
            # For geometry optimization - OPTGEOM block comes directly after coordinates
            if (optimization_settings or {}).get("fixed_atoms"):       # CRY-KW1: FRAGMENT's labels
                from .d12_constants import fragment_labels, fragment_refusal
                orbits, why = deck_orbit_sizes(symbols, positions, dimensionality, {"SLAB": layer_group,
                                               "POLYMER": rod_group, "MOLECULE": point_group}.get(dimensionality, spacegroup),
                                               [a, b, c, alpha, beta, gamma],
                                               "0 1 0" if (spacegroup not in MULTI_ORIGIN_SPACEGROUPS and is_trigonal(
                                                   spacegroup) and use_rhombohedral_axes) else origin_directive)
                labels, why = fragment_labels(optimization_settings["fixed_atoms"], orbits) if orbits else (None, why)
                why = why or fragment_refusal(dimensionality, labels, optimization_type)
                if why:
                    ui.err(f"Not writing {os.path.basename(output_file)}: {why}")
                    f.discard()
                    return False
                optimization_settings = dict(optimization_settings, fragment_labels=labels)
            write_optimization_section(f, optimization_type, optimization_settings)
        elif calculation_type == "FREQ":
            # For frequency calculation - FREQCALC block comes directly after coordinates
            # Crystal system with the lattice centering ("cubic-F"): there is no
            # CRYSTAL output here to read the centering from, and without it
            # the automatic phonon path was the primitive one for every group
            # (Fd-3m got simple-cubic M-G-R-X-G; opt2d12 gives X-G-L-W-G)
            crystal_system = crystal_system_with_lattice(spacegroup)
            # a molecule written in its point group: central differences unless a derivative was set
            from .d12_calc_freq import point_group_derivative
            freq_settings, said = point_group_derivative(freq_settings, dimensionality, point_group)
            if said:
                ui.print(said)
            try:
                write_frequency_section(f, freq_settings, crystal_system, spacegroup)
            except PhononDispersionRefused as exc:      # a label of the band path this structure does not have
                ui.err(f"Not writing {os.path.basename(output_file)}: {exc}")
                f.discard()
                return False
        # For single point calculations, no additional sections needed

        # Handle HF and DFT methods differently
        if method == "HF":
            hf_method = options.get("hf_method", "RHF")

            # Handle 3C methods and basis sets
            if hf_method in ["HF3C", "HFSOL3C"]:
                # These are HF methods with corrections, write basis set
                print("BASISSET", file=f)
                print(basis_set, file=f)
                # Spin on gives an unrestricted HF-3c run: UHF (manual p. 131),
                # the open-shell HF that SPIN is in the DFT 3c methods, written
                # where opt2d12 writes it. The HF-3c block keeps its own END (p. 158).
                if is_spin_polarized:
                    print("UHF", file=f)

                # Add 3C corrections
                if hf_method == "HF3C":
                    caution = hf3c_metal_warning(atomic_numbers)
                    if caution:
                        ui.warn(f"Warning: {caution}")
                    print("HF3C", file=f)
                    print("END", file=f)
                elif hf_method == "HFSOL3C":
                    print("HFSOL3C", file=f)
                    print("END", file=f)
            else:
                # Standard HF methods (RHF, UHF)
                # Write basis set
                if basis_set_type == "INTERNAL":
                    print("BASISSET", file=f)
                    print(basis_set, file=f)
                else:
                    # External basis set handling - need END to close geometry section
                    # Note: read_basis_file handles ECP element naming (+200 for Z >= 37)
                    print("END", file=f)
                    unique_atoms = set(atomic_numbers)
                    for atom_num in sorted(unique_atoms):
                        try:
                            basis_content = read_basis_file(basis_set, atom_num, "EXTERNAL")
                        except BasisFileError as exc:
                            ui.err(f"Not writing {os.path.basename(output_file)}: {exc}")
                            f.discard()
                            return False
                        print(basis_content, file=f, end="")
                    print("99 0", file=f)
                    print("END", file=f)

                # For UHF, add the UHF keyword
                if hf_method == "UHF":
                    print("UHF", file=f)

        else:  # DFT method
            dft_functional = options.get("dft_functional", "")

            # Handle method_modifications
            if "method_modifications" in options:
                modifications = options["method_modifications"]
                if "functional" in modifications:
                    ui.print(
                        f"Overriding functional from method_modifications: {modifications['functional']}"
                    )
                    dft_functional = modifications["functional"]
                    # Update 3C method flag if needed
                    if "3C" in dft_functional:
                        options["is_3c_method"] = True

            # Also check if functional is directly specified (for backward compatibility)
            if not dft_functional and "functional" in options:
                dft_functional = options["functional"]
                if "3C" in dft_functional:
                    options["is_3c_method"] = True

            use_dispersion = options.get("use_dispersion", False)
            dft_grid = options.get("dft_grid")  # Can be None for 3C methods

            # Write basis set
            if basis_set_type == "INTERNAL":
                print("BASISSET", file=f)
                print(basis_set, file=f)
            else:
                # External basis set handling - need END to close geometry section
                # Note: read_basis_file handles ECP element naming (+200 for Z >= 37)
                print("END", file=f)
                unique_atoms = set(atomic_numbers)
                for atom_num in sorted(unique_atoms):
                    try:
                        basis_content = read_basis_file(basis_set, atom_num, "EXTERNAL")
                    except BasisFileError as exc:
                        ui.err(f"Not writing {os.path.basename(output_file)}: {exc}")
                        f.discard()
                        return False
                    print(basis_content, file=f, end="")
                print("99 0", file=f)
                print("END", file=f)

            # Write DFT section
            write_dft_section(
                f, dft_functional, use_dispersion, dft_grid, is_spin_polarized,
                dispersion_form=options.get("dispersion_form"),
            )
            if options.get("gcp") == "GCPAUTO":     # CRY-KW1: gCP after the DFT/DFTD3 block (manual pp. 156-157)
                from .d12_constants import gcp_refusal
                why = gcp_refusal(dict(options, method_type="DFT", functional=dft_functional))
                if why:
                    ui.err(f"Not writing {os.path.basename(output_file)}: {why}")
                    f.discard()
                    return False
                print("GCPAUTO", file=f)

        # Write SCF parameters
        # Prepare k-points
        ka, kb, kc = generate_k_points(a, b, c, dimensionality, spacegroup)
        if dimensionality == "SLAB":
            ka, kb, kc = slab_k_points((ka, kb, kc), layer_group, [a, b])
        # A mesh set for this deck (the custom route's k-point mesh, an options file's
        # k_points_for_all_files: opt2d12's key and forms) replaces the one from the cell.
        # Two numbers are CRYSTAL's one-line "IS ISP", three the per-axis factors (manual
        # pp. 124-125); the non-periodic factors are 1 (p. 124). A mesh that gives directions
        # the symmetry makes equivalent different factors is refused, not changed: CRYSTAL
        # stops on it (SHRINK BREAKS SYMMETRY, symmetric_k_points) and the manual names no
        # rule MACE could apply instead. Absent or "auto": the mesh above, as before.
        shrink_isp, k_set = None, False
        if options.get("k_points_for_all_files") is not None and dimensionality != "MOLECULE":
            from .d12_constants import k_mesh_text, typed_k_mesh
            from .CRYSTALOptToD12 import set_k_mesh
            mesh = k_mesh_text(options["k_points_for_all_files"])
            if mesh is None:
                ui.err(f"Not writing {os.path.basename(output_file)}: k_points_for_all_files is "
                       f"{options['k_points_for_all_files']!r}, not a k-point mesh")
                f.discard()
                return False
            if set_k_mesh(options, mesh, None) is not None:
                # each deck is checked here: with several CIFs the one answer may not fit every
                # file's group (one structure: also at the question, deck_k_group)
                group = layer_group if dimensionality == "SLAB" else spacegroup
                (ka, kb, kc), shrink_isp, why = typed_k_mesh(mesh, dimensionality, group)
                if why:
                    ui.err(f"Not writing {os.path.basename(output_file)}: {why}")
                    f.discard()
                    return False
                k_set = True

        # SPINLOCK needs an open-shell Hamiltonian to act on (UHF or DFT/SPIN).
        # Every DFT arm writes SPIN when spin-polarized, and on the HF path UHF
        # and a spin-polarized HF-3c/HFsol-3c (written UHF above) do - RHF stays
        # closed shell, so a lock there would be written against a Hamiltonian
        # that cannot carry it.
        spinlock = options.get("spinlock", 0) if is_spin_polarized else 0
        if spinlock and method == "HF" and options.get("hf_method", "RHF") not in ("UHF", "HF3C", "HFSOL3C"):
            ui.warn(
                f"SPINLOCK needs an open-shell Hamiltonian; "
                f"{options.get('hf_method', 'RHF')} is closed-shell - omitting SPINLOCK."
            )
            spinlock = 0

        write_scf_section(
            f,
            tolerances,
            (ka, kb, kc),
            dimensionality,
            use_smearing,
            smearing_width,
            scf_method,
            scf_maxcycle,
            fmixing,
            len(atomic_numbers),
            spacegroup,
            # Emit a configured fixed spin state only for spin-polarized systems;
            # a missing/zero value leaves the SCF block unchanged. Previously a
            # configured SPINLOCK never reached any active writer.
            spinlock=spinlock,
            # Preserve the configured SCF-cycle count for the lock (else the writer
            # falls back to DEFAULT_SPINLOCK_CYCLES and a non-default count is lost).
            spinlock_cycles=options.get("spinlock_cycles", DEFAULT_SPINLOCK_CYCLES),
            # Restart from a predecessor's density matrix. Opt-in: it is only
            # correct when the staged fort.20 really belongs to THIS geometry
            # and basis set, which the caller knows and this writer does not.
            guessp=bool(options.get("guessp", False)),
            # The "Enable PPAN?" answer (or an options file's scf_settings
            # ppan); yes when nothing answered it.
            ppan=bool((options.get("scf_settings") or {}).get("ppan", True)),
            # a mesh set for this deck is written as given (its ISP too)
            preserve_directional=k_set,
            shrink_isp=shrink_isp,
            # the advanced SCF answers (or an options file's scf_settings), as opt2d12 passes them:
            # LEVSHIFT, HISTDIIS, BIPOSIZE/EXCHSIZE and direct SCF (decision 58)
            **scf_answers(options.get("scf_settings") or {}, len(atomic_numbers)),
        )

        # Note: The single END at the very end is written by write_scf_section

        if options.get("soc"):
            refusal = f.finish()
            if refusal:
                ui.err(f"Not writing {os.path.basename(output_file)}: {refusal}")
                return False
            # No parent to tell a metal by: one warning per run for SOC decks
            # without SMEAR ("smear" in the options file adds it).
            if not deck_has_smear(f.written):
                cif_metal_warning_once(ui.warn)

    if charge_setup is not None:
        from . import ion_charges as ic

        with open(output_file) as fh:
            written = fh.read()
        charged = ic.apply_charge_setup(written, charge_setup)
        # the records go in after the SOC deck was written: checked as it checks its own
        refusal = soc_charge_records_refusal(charged, options.get("soc_basis")) if options.get("soc") else None
        if refusal:
            try:
                os.remove(output_file)
            except OSError:
                pass
            ui.err(f"Not writing {os.path.basename(output_file)}: {refusal}")
            return False
        with atomic_deck(output_file) as f:
            f.write(charged)
        for line in charge_setup.report:
            ui.print(f"  Charge: {line}")
        for line in charge_setup.warnings:
            ui.warn(f"  {line}")

    return True


def _warn_preopt_geometry(cif_file, calc_type):
    """A CIF marked by `mace preopt` or the GUI's Clean as an FF/ML starting
    geometry: a non-OPT deck from it is not meaningful. One line on stderr;
    the options, the questions and the deck stay exactly as they are."""
    from mace.preopt import marker
    try:
        text = marker.convert_warning(os.path.basename(cif_file), marker.read(cif_file), calc_type)
    except Exception:
        return
    if text:
        print(text, file=sys.stderr)


# The lattice centerings: a conventional cell's copies of each atom, CRYSTAL's full atom list being
# the primitive cell's (its table "ATOMS IN THE UNIT CELL"); R in hexagonal axes (directive 0 0 0)
_CENTERING = {"P": 1, "A": 2, "B": 2, "C": 2, "I": 2, "F": 4, "R": 3}


def deck_orbit_sizes(symbols, positions, dimensionality, group, cellpar, origin_directive="0 0 0"):
    """Each listed atom's orbit size in CRYSTAL's full atom list, which prints each irreducible
    atom followed by its symmetry copies (d12_constants.output_atom_groups): (sizes, None), or
    (None, why) when MACE cannot know it before the run. A deck in group 1 (P1, a molecule) lists
    the full list; a symmetrized 3D deck: ASE's expansion of each atom in the deck's ITA setting
    (directive 0 0 1 = origin choice 1, else 2 for the two-origin groups), over the centering."""
    n = len(symbols)
    if group == 1:
        return [1] * n, None
    if dimensionality != "CRYSTAL":
        what = {"SLAB": "layer", "POLYMER": "rod"}.get(dimensionality, "point")
        return None, (f"fixed atoms are numbered on CRYSTAL's full atom list, which MACE knows before the run "
                      f"for a deck in P1 or a symmetrized 3D one, not this {what} group {group}: write the deck "
                      f"in P1, or set fixed atoms on a follow-up (opt2d12 reads the parent's atom list)")
    letter = str(SPACEGROUP_SYMBOLS.get(group, "P"))[:1].upper()
    if origin_directive == "0 1 0" or letter not in _CENTERING:
        return None, (f"fixed atoms in space group {group} with rhombohedral axes: write the deck in P1, or set "
                      f"fixed atoms on a follow-up (opt2d12 reads the parent's atom list)")
    setting = 1 if (group in MULTI_ORIGIN_SPACEGROUPS and origin_directive == "0 0 1") else (
        2 if group in MULTI_ORIGIN_SPACEGROUPS else 1)
    sizes = []
    for symbol, position in zip(symbols, positions):
        count = len(_expand_in_origin([symbol], [position], group, cellpar, setting))
        if count % _CENTERING[letter]:
            return None, (f"fixed atoms: atom {len(sizes) + 1}'s copies in space group {group} do not divide by "
                          f"its centering; write the deck in P1")
        sizes.append(count // _CENTERING[letter])
    return sizes, None


def deck_k_group(cif_file, options):
    """The group a typed k-point mesh is checked against at mace convert's question when it
    converts one structure, as create_d12_file finds it: the space group the deck is written in
    (1 in P1, else the CIF's), a slab's layer group (options' layer_group, else
    LAYER_GROUP_FROM_SPACEGROUP's). None when it is not known before the deck is written (the CIF
    does not parse without questions, a polymer or molecule, no layer group for the space group):
    the mesh is then checked at write time only, as every deck is."""
    try:
        cif_data = parse_cif(cif_file, interactive=False)
    except (Exception, SystemExit):
        return None
    spacegroup = 1 if options.get("symmetry_handling") == "P1" else cif_data.get("spacegroup")
    dimensionality = options.get("dimensionality") or detected_kind(cif_file, options.get("cif_setting"))[0]
    if dimensionality == "SLAB":
        group = options.get("layer_group")
        if group is not None:
            return group if isinstance(group, int) and not isinstance(group, bool) else None
        return LAYER_GROUP_FROM_SPACEGROUP.get(spacegroup)
    return spacegroup if dimensionality == "CRYSTAL" else None


def deck_fixed_atoms_refusal(cif_file, options):
    """Why mace convert does not ask "Keep some atoms fixed" when it converts one structure, or
    None: a slab or chain written in a layer or rod group other than 1 (the group create_d12_file
    writes: options' layer_group / rod_group, else the space group's in LAYER_GROUP_FROM_SPACEGROUP /
    ROD_GROUP_FROM_SPACEGROUP, 1 in P1), whose full atom list MACE cannot number before the run
    (deck_orbit_sizes' reason). A 3D deck, a molecule (point group 1), a group not known before the
    deck is written, or several structures: the question is asked and each deck checked at write time."""
    dimensionality = options.get("dimensionality") or detected_kind(cif_file, options.get("cif_setting"))[0]
    if dimensionality not in ("SLAB", "POLYMER"):
        return None
    try:
        cif_data = parse_cif(cif_file, interactive=False)
    except (Exception, SystemExit):  # boundary: a CIF that needs questions to parse: asked, checked at write time
        return None
    spacegroup = 1 if options.get("symmetry_handling") == "P1" else cif_data.get("spacegroup")
    key, table = (("layer_group", LAYER_GROUP_FROM_SPACEGROUP) if dimensionality == "SLAB"
                  else ("rod_group", ROD_GROUP_FROM_SPACEGROUP))
    group = options.get(key)
    if group is None:
        group = table.get(spacegroup)
    if not isinstance(group, int) or isinstance(group, bool) or group == 1:
        return None
    return deck_orbit_sizes([], [], dimensionality, group, None)[1]


#: the switch's key in the options (mace convert --atomspin; GUI Setup's Starting spins; MCP setup_d12_*'s
#: ``charged``): {site label or element: 1, -1 or 0}, or "none" (a magnetic CIF's own spins off)
ATOMSPIN_KEY = "atomspin"
ATOMSPIN_VALUES = "'atomspin' takes 1 (alpha), -1 (beta) or 0 per site, not {value!r}"
ATOMSPIN_PAIRS = "'atomspin' takes Site=spin or Element=spin pairs, or none, not {value!r}"
SPINS_GROUP = ("the deck uses {got}, the group that keeps the starting spins; without them the CIF is {plain}")
SPINS_CLOSED = "the deck is closed shell (spin off): no ATOMSPIN is written for the starting spins of {name}"
SPINS_GUESSP = "the starting spins of {name} are not written: {reason}"
_DIM_OF = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}


class SpinRefused(Exception):
    """A starting-spin switch that names nothing in the structure, or a spin record the deck cannot take: the
    reason, and nothing is written (mace convert exits 2)."""


class NoneWritten(SpinRefused):
    """No file of the folder gave a deck; each one's reason is said already."""


def parse_atomspin(tokens):
    """``--atomspin``'s values (one pair per flag, or comma-joined pairs): ``{key: spin}``, or ``"none"``; the keys
    as ``mace.codes.schema`` reads a site map's (an element symbol in its own case, else a site label)."""
    from mace.codes import schema
    items = [t for tok in tokens for t in re.split(r"[\s,]+", str(tok).strip()) if t]
    if [t.lower() for t in items] == ["none"]:
        return "none"
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SpinRefused(ATOMSPIN_PAIRS.format(value=item))
        try:
            spin = int(value)
        except ValueError:
            spin = None
        if spin not in (1, 0, -1) or value.strip() not in ("1", "+1", "0", "-1"):
            raise SpinRefused(ATOMSPIN_VALUES.format(value=value))
        try:
            key = schema._site_key(_ATOMSPIN_SPEC, key)
        except ValueError as e:
            raise SpinRefused(str(e))
        out[key] = spin
    return out


class _AtomspinSpec:
    key = "atomspin"


_ATOMSPIN_SPEC = _AtomspinSpec()


def _spin_cell(cif_file, options, folder, turned=None):
    """None for a CIF without starting spins (the deck is written as it always was); else the CIF that
    ``handoff_in.spin_cell`` writes in ``folder`` in the symmetry the spins allow, with its ATOMSPIN pairs and
    notes. The spins: a magnetic CIF's moment signs (``mace.utils.mcif``), then ``options["atomspin"]`` per site
    label or element (``"none"`` turns the file's off). ``turned``: the atoms of the cell turned for this deck
    (``deck_cell``), taken in place of the file's."""
    import dataclasses as _dc
    given = options.get(ATOMSPIN_KEY)
    magnetic = cif_file.lower().endswith(".mcif")
    if not magnetic and (not given or given == "none"):
        return None
    from mace.codes import cli, schema
    from mace.codes.crystal import atomspin, handoff_in
    from mace.core.dimensionality import pbc_for
    from mace.core.structure import Structure
    name = os.path.basename(cif_file)
    try:
        atoms = turned
        if atoms is None:
            mark, atoms = _ATOMSPIN_READ.pop(cif_file, (None, None))        # read once (FIX-P3r B11)
            if atoms is None or mark != content_mark(cif_file):
                atoms = cli._read_cif(Path(cif_file))
    except cli._Refused as e:
        raise SpinRefused(str(e))
    d = _DIM_OF.get(str(options.get("dimensionality", "CRYSTAL")).upper(), 3)
    structure = Structure.from_ase(cli._whole(atoms, pbc_for(d), name=name), pbc=pbc_for(d))
    spins = [0 if abs(m) < 0.01 else (1 if m > 0 else -1) for m in (structure.magmoms or [0.0] * len(atoms))]
    if given == "none":
        spins = [0] * len(spins)
    elif given:
        problem = schema.site_problem("atomspin", given, structure)
        if problem:
            raise SpinRefused(problem)
        symbols = [schema._SYMBOLS[z - 1] for z in structure.numbers]
        labels = structure.labels or ("",) * len(symbols)
        for i, (el, lab) in enumerate(zip(symbols, labels)):
            if el in given:
                spins[i] = int(given[el])
            elif lab in given:
                spins[i] = int(given[lab])
    notes = []
    on = any(spins)
    if on and not options.get("is_spin_polarized", True):
        notes.append(SPINS_CLOSED.format(name=name))
        on = False
    if on and (options.get("guessp") or options.get("guessp_restart")):
        if given and given != "none":
            raise SpinRefused(atomspin.GUESSP_REFUSED)
        notes.append(SPINS_GUESSP.format(name=name, reason=atomspin.GUESSP_REFUSED))
        on = False
    structure = _dc.replace(structure, magmoms=tuple(float(s) for s in spins))
    tol = float(options.get("symmetry_tolerance", 1e-5))
    header = ["# MACE: %s with its starting spins, for a CRYSTAL deck" % name]
    cell = handoff_in.spin_cell(structure, folder, tol=tol, spins=on, child=handoff_in._child_label(),
                                header=header, p1=options.get("symmetry_handling") == "P1")
    if on and d == 3 and cell.space_group["number"] > 1:
        rows, positions = handoff_in._boxed(structure)
        fractions = handoff_in._fractions(rows, positions)
        plain = handoff_in._dataset(rows, fractions, list(structure.numbers), tol)
        if plain is not None and int(handoff_in._value(plain, "number")) != cell.space_group["number"]:
            got = "%s (%d)" % (str(cell.space_group["symbol"]).replace(" ", ""), cell.space_group["number"])
            notes.append(SPINS_GROUP.format(got=got, plain=handoff_in._group_text(plain)))
    return cell._replace(notes=tuple(notes) + cell.notes)


#: the CIFs read for the sites' check or the kind, {path: (content_mark, atoms)}, for ``_spin_cell`` to take instead
#: of reading each again; ``_kept`` gives an entry back only while the file holds what was read
_ATOMSPIN_READ = {}


def content_mark(path):
    """The SHA-256 of a file's bytes, None when it cannot be read: what was read of a CIF belongs to its content, not
    to its name, size or time (a file can be replaced by one of the same size within the clock's resolution)."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _kept(store, key, cif_file, read):
    """``read()``, kept in ``store`` under ``key`` for as long as ``cif_file`` holds the same bytes. A file that
    changes while it is read is not kept."""
    mark = content_mark(cif_file)
    kept = store.get(key)
    if kept is not None and mark is not None and kept[0] == mark:
        return kept[1]
    store.pop(key, None)
    value = read()
    if mark is not None and content_mark(cif_file) == mark:
        store[key] = (mark, value)
    return value


def _check_atomspin_sites(cif_files, options):
    """``--atomspin``'s sites checked against every CIF of a folder before the first deck is written: the first
    problem is raised (``SpinRefused``, the file named); a file that cannot be read is left to its own error."""
    given = options.get(ATOMSPIN_KEY)
    if not isinstance(given, dict) or not given:
        return
    from mace.codes import cli, schema
    from mace.core.structure import Structure
    for cif_file in cif_files:
        try:
            _ATOMSPIN_READ.pop(cif_file, None)          # read here, not quietly: the reader's own lines are said
            atoms = _kept(_ATOMSPIN_READ, cif_file, cif_file, lambda: cli._read_cif(Path(cif_file)))
        except (cli._Refused, ValueError, OSError):
            continue
        problem = schema.site_problem("atomspin", given, Structure.from_ase(atoms, pbc=(True, True, True)))
        if problem:
            raise SpinRefused(f"{os.path.basename(cif_file)}: {problem}")


#: a kind in a note's words, and its number of periodic directions (--dimensionality)
_KIND_WORDS = {"SLAB": "2D slab", "POLYMER": "1D polymer", "MOLECULE": "0D molecule"}
_KIND_N = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}
#: what turning a cell for a kind's deck does (a rigid motion: every distance is kept)
_TURN_WORDS = {"SLAB": "turned so the vacuum is along c", "POLYMER": "turned so the chain is along a",
               "MOLECULE": "moved into a cubic box"}
#: what detected_kind found, {(path, cif_setting): (content_mark, found)}: a folder's CIFs are read once for the
#: questions and the decks, and again when a file was replaced in between (``_kept``)
_DETECTED = {}


def _quiet(read):
    """``read()`` with the CIF reader's own lines held back: they are said where the deck's reader reads the file."""
    import contextlib
    import io
    from mace.utils import cif_symbols, folder_settings
    said, held = set(folder_settings._said), list(cif_symbols._NOTES)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return read()
    finally:
        folder_settings._said.clear()
        folder_settings._said.update(said)
        cif_symbols._NOTES[:] = held


def _say_missing(cif_file):
    """The reader's line about missing atoms for a CIF that no reader reads aloud: its deck is written from a file
    made from it (a turned cell, starting spins). Said once (``folder_settings.note``)."""
    from mace.utils import cif_symbols, mcif
    lines = []
    reader = mcif.read_mcif if cif_file.lower().endswith(".mcif") else cif_symbols.read_cif
    try:
        _quiet(lambda: reader(cif_file, warn=lines.append))
    except Exception:  # boundary: a file that cannot be read has its own error at its deck
        return
    for line in lines:
        cif_symbols._say(line)


def _cif_atoms(cif_file, cif_setting=None):
    """Every atom of a CIF's cell as ``mace convert --code qe`` reads it (``mace.codes.cli._read_cif``), read once per
    content of the file and kept where ``_spin_cell`` takes it (``_ATOMSPIN_READ``); with a setting (--cif-setting) as
    ``mace.utils.read_as`` reads the file in it."""
    from mace.codes import cli
    if cif_setting:
        from mace.utils import read_as
        return _quiet(lambda: read_as.read_atoms(Path(cif_file), cif_setting)[0])
    return _kept(_ATOMSPIN_READ, cif_file, cif_file, lambda: _quiet(lambda: cli._read_cif(Path(cif_file))))


def detected_kind(cif_file, cif_setting=None):
    """``(kind, widths, vacuum axes)`` of a CIF, as ``mace convert --code qe`` and ``--code lammps`` read it:
    ``mace.codes.cli.detected_pbc`` (at least 5 Å of empty space between atom surfaces along a lattice vector makes it
    non-periodic) gives the kind, CRYSTAL, SLAB, POLYMER or MOLECULE; ``widths`` is the surface gap per lattice vector
    in Å (``mace.core.dimensionality.gaps``) and ``vacuum axes`` the letters of the non-periodic vectors (``["c"]``
    for a slab with its vacuum along c). A CIF the reader cannot read is CRYSTAL with no widths: its own error comes
    when its deck is written."""
    def read():
        from ase.data import covalent_radii
        from mace.codes import cli
        from mace.core.dimensionality import DIM_LABELS, gaps
        try:
            atoms = _cif_atoms(cif_file, cif_setting)
            flags = cli.detected_pbc(atoms)
            widths = gaps(atoms.cell[:], atoms.positions, [float(covalent_radii[z]) for z in atoms.numbers])
        except Exception:  # boundary: a CIF the reader refuses or cannot read: its own error comes at its deck
            return "CRYSTAL", None, []
        return (DIM_LABELS[sum(flags)], tuple(float(w) for w in widths),
                ["abc"[i] for i in range(3) if not flags[i]])
    return _kept(_DETECTED, (cif_file, cif_setting or None), cif_file, read)


#: the low-dimensional group settings and the kinds they are for
_GROUP_ANSWERS = (("layer_group", ("SLAB",)), ("rod_group", ("POLYMER",)), ("freq_rod_group", ("POLYMER",)),
                  ("point_group", ("MOLECULE",)), ("low_dim_symmetry", ("POLYMER", "MOLECULE")))
CHANGED = "{name} changed while the questions were open"
KIND_CHANGED = CHANGED + ": it was a {old} and is now a {new}"
ATOM_NUMBERS_OLD = "the atom numbers given are those of the file as it was"
FOR_OLD = "{what} given is for the file as it was"


def _kind_text(kind):
    return "3D crystal" if kind == "CRYSTAL" else _KIND_WORDS[kind]


def asked_of(cif_directory, cif_setting=None, found=None):
    """{CIF: (content_mark, kind)} of a folder when mace convert's questions begin (``found``: its ``detected_kinds``,
    taken just now; None when --dimensionality names the kind, which is then None here)."""
    if found is None:
        return {path: (content_mark(path), None) for path in cif_files_in(cif_directory)}
    return {path: (_DETECTED.get((path, cif_setting or None), (None,))[0], kind) for path, (kind, _, _) in found}


def kind_change(cif_file, options, asked):
    """``(old, new)`` when a CIF shows another kind now than the one mace convert's questions were asked for, else
    None. ``asked``: ``asked_of``; None outside a run with questions. A kind typed against what the files showed stays
    typed; the kind the files showed, taken at the question, follows the file. A file that cannot be read now has its
    own error at its deck."""
    old = (asked or {}).get(cif_file, (None, None))[1]
    typed = options.get("dimensionality")
    if old is None or (typed and {kind for _, kind in asked.values()} != {typed}):
        return None
    new, widths, _ = detected_kind(cif_file, options.get("cif_setting"))
    return None if widths is None or new == old else (old, new)


def _numbers_atoms(options, opt, freq):
    """Whether an answer names atoms by their number: fixed atoms, site states, the hydrogen of ANHARM, isotopes."""
    return bool(opt.get("fixed_atoms") or options.get("site_states") or freq.get("anharm_settings")
                or freq.get("isotopes") or freq.get("fragment"))


def _calc_answers(options):
    """The answers of the calculation asked for: (an optimization's, a frequency run's)."""
    calc = options.get("calculation_type")
    return ((options.get("optimization_settings") or {}) if calc == "OPT" else {},
            (options.get("frequency_settings") or {}) if calc in ("FREQ", "QHA") else {})


def _old_file_only(options, opt, freq):
    """Why an answer holds for the file as it was and for no other content, or None: atom numbers, the setting its
    coordinates are in (cif_setting), the dielectric tensor of WANG, the mode numbers of its frequency run."""
    if _numbers_atoms(options, opt, freq):
        return ATOM_NUMBERS_OLD
    for what, given in ((f"the setting {options.get('cif_setting')}", options.get("cif_setting")),
                        ("the dielectric tensor", freq.get("wang"))):
        if given:
            return FOR_OLD.format(what=what)
    if freq.get("anhapes"):
        return "the mode numbers given are those of the file as it was"
    return None


def answers_refusal(options, old, new):
    """Why the answers given for a file of kind ``old`` do not all apply now that it is a ``new`` one, or None."""
    opt, freq = _calc_answers(options)
    pressure = opt.get("external_pressure")
    if new != "CRYSTAL" and isinstance(pressure, dict) and pressure.get("pressure"):
        return "a target pressure is for a 3D crystal only"
    if new != "CRYSTAL" and opt and "CVOLOPT" in (options.get("optimization_type"), opt.get("type")):
        return "an optimization at constant volume is for a 3D crystal only"
    if new == "MOLECULE" and opt and (opt.get("type") or options.get("optimization_type")) in ("CELLONLY", "ITATOCEL"):
        return "the optimization type chosen moves a cell, and a molecule has none"
    if options.get("k_points_for_all_files") not in (None, "auto"):
        return f"the k-point mesh was given for a {_kind_text(old)}"
    if freq.get("scelphono"):
        return f"the phonon supercell was chosen for a {_kind_text(old)}"
    why = _old_file_only(options, opt, freq)
    if why:
        return why
    if any(old in kinds and options.get(key) is not None for key, kinds in _GROUP_ANSWERS):
        return f"the symmetry was chosen for a {_kind_text(old)}"
    return None


def _old_answers(options, kind):
    """``(refusal, kept)`` for a file of the same ``kind`` with another content: why an answer that belongs to the
    file as it was cannot be used (``_old_file_only``, a group named by its number; group 1 fits every file), else the
    answers that are used and may not suit it (a k-point mesh, a phonon supercell or band path, starting spins by site
    label, a locked spin, a net charge)."""
    from mace.codes import schema
    opt, freq = _calc_answers(options)
    why = _old_file_only(options, opt, freq)
    if why:
        return why, []
    for key, kinds in _GROUP_ANSWERS:
        if key in ("layer_group", "rod_group", "point_group") and kind in kinds and options.get(key) not in (None, 1):
            return f"{key.replace('_', ' ')} {options[key]} was given for the file as it was", []
    spins, bands = options.get(ATOMSPIN_KEY), freq.get("bands") or {}
    kept = [("the k-point mesh", options.get("k_points_for_all_files") not in (None, "auto")),
            ("the phonon supercell", freq.get("scelphono")),
            ("the phonon band path", isinstance(bands.get("path"), list) and not bands.get("auto_path")),
            ("the spin lock (SPINLOCK)", options.get("spinlock")), ("the net charge", options.get("net_charge")),
            ("the starting spins by site label", isinstance(spins, dict) and set(spins) - set(schema._SYMBOLS))]
    return None, [what for what, given in kept if given]


def file_change(cif_file, options, asked):
    """What the change of a CIF during mace convert's questions means for its deck: ``(kind change or None, refusal or
    None, warning or None)``, the last two as printed; all None when nothing changed or no answer depends on it."""
    if not asked or cif_file not in asked:
        return None, None, None
    if content_mark(cif_file) == asked[cif_file][0]:    # first: a setting typed at a question can read another kind
        return None, None, None
    name = os.path.basename(cif_file)
    change = kind_change(cif_file, options, asked)
    if change:
        told = KIND_CHANGED.format(name=name, old=_kind_text(change[0]), new=_kind_text(change[1]))
        why = answers_refusal(options, *change)
        warning = f"{told}; its deck is written for the file as it is now, with your answers."
    else:
        told = CHANGED.format(name=name)
        why, kept = _old_answers(options, options.get("dimensionality")
                                 or detected_kind(cif_file, options.get("cif_setting"))[0])
        warning = f"{told}; its deck uses {' and '.join(kept)} chosen for the file as it was." if kept else None
    if why:
        return change, f"{told}, and {why}. No deck was written for it: run mace convert again.", None
    return change, None, warning


def cif_files_in(cif_directory):
    """The CIF files ``mace convert --cif-dir`` reads, each as ``os.path.join(cif_directory, name)``: the ``.cif``
    files, then the magnetic ``.mcif`` files (their spins become ATOMSPIN), each suffix in any case (``NiO.CIF``), in
    the folder's own order; hidden files and subfolders' files are not read."""
    try:
        entries = os.listdir(cif_directory)
    except OSError:
        return []
    entries = [e for e in entries if not e.startswith(".")]
    return [os.path.join(cif_directory, e) for suffix in (".cif", ".mcif") for e in entries
            if e.lower().endswith(suffix)]


def cif_stem(cif_file):
    """The stem a CIF's deck is named by: the file name without ``.mcif`` or ``.cif`` (any case; 1.1.6's rule for a
    lower-case ``.cif``, which removes every ``.cif`` of the name, is kept)."""
    name = os.path.basename(cif_file)
    if name.lower().endswith(".mcif"):
        return name[:-len(".mcif")]
    if name.endswith(".cif"):
        return name.replace(".cif", "")
    return name[:-len(".cif")]


def deck_name(base_name, dimensionality, options):
    """The file name of the deck of ``base_name`` (the CIF's stem, or its run name) written as ``dimensionality``
    with ``options``: ``<base>_<dimensionality>_<calculation>_<symmetry>_<method>[_SOC]_<basis set>.d12``."""
    calc_type = options["calculation_type"]

    # Method identifier
    if options["method"] == "HF":
        method_name = options.get("hf_method", "RHF")
    else:
        method_name = options.get("dft_functional", "")

        # Handle method_modifications for filename
        if "method_modifications" in options:
            modifications = options["method_modifications"]
            if "functional" in modifications:
                method_name = modifications["functional"]

        # Also check if functional is directly specified
        if not method_name and "functional" in options:
            method_name = options["functional"]

        # Don't add -D3 to 3C methods or if dispersion is already included in
        # the name. The "-D3" guard was missing, so a functional carried over
        # from a parsed source (e.g. "B3LYP-D3") got doubled to "B3LYP-D3-D3"
        # in continuation filenames. An opt-in dispersion form names itself
        # (d12_constants.dispersion_name: -D2, -D3ZERO, -D3-3B, -D3ZERO-3B).
        if (
            options.get("use_dispersion")
            and "-3C" not in method_name
            and "3C" not in method_name
        ):
            from .d12_constants import dispersion_name
            method_name = dispersion_name(method_name, options.get("dispersion_form"))

    symmetry_tag = "P1" if options["symmetry_handling"] == "P1" else "symm"

    if options["basis_set_type"] == "EXTERNAL":
        basis_name = os.path.basename(options["basis_set"].rstrip("/"))
    else:
        basis_name = options["basis_set"]

    # a two-component SOC deck is named apart from the scalar one
    soc_tag = "_SOC" if options.get("soc") else ""
    return (f"{base_name}_{dimensionality}_{calc_type}_{symmetry_tag}_"
            f"{method_name}{soc_tag}_{basis_name}.d12")


class NamesRefused(ValueError):
    """A name given with --name that cannot be used (``mace.core.names``' reason): exit status 2."""


def plan_decks(cif_files, output_directory, recorded, options, explicit=None):
    """The stem each CIF's deck takes in ``output_directory`` (a file target, ``mace.core.names``): {cif: run name}.

    The key is the CIF's stem (``cif_stem``), compared without case: two CIFs of one stem (``NiO.cif``, ``NiO.mcif``;
    ``nio.cif``, ``NiO.cif``) are named apart, every other deck keeps its name. The decks of this run's form the folder
    holds are the target's names: with ``recorded`` (an output folder the user named, not a stage) the folder's record
    says which CIF wrote one, and that CIF keeps its name; a deck without a record entry is replaced by the one CIF of
    its stem (1.1.6's rule) and kept when two or more have it (round 252 A). The table of names and one line per deck
    another CIF wrote are printed when the rule acted. ``explicit``: {resolved CIF: name} (--name).
    ``NamesRefused`` with the reason for a name that cannot be used."""
    from mace.core import names
    from .CrystalOutToCif import WRITTEN_FROM, NOT_RECORDED
    entries = {}
    if recorded:
        entries = names.record.read(output_directory)
        if entries == names.record.INVALID:
            ui.print(names.record.invalid_note(output_directory))
            entries = {}
    kinds = sorted(_KIND_N, key=len, reverse=True)
    tail = deck_name("", "X", options)[len("_X"):]       # what follows the dimensionality in every deck of this run
    try:
        listed = [f for f in os.listdir(output_directory) if os.path.isfile(os.path.join(output_directory, f))]
    except OSError:
        listed = []
    present = {}
    for f in sorted(listed):
        if len(f) <= len(tail) or not f.lower().endswith(tail.lower()):
            continue
        head = f[:-len(tail)]
        kind = next((k for k in kinds if head.upper().endswith("_" + k)), None)
        if kind is not None and len(head) > len(kind) + 1:
            present.setdefault(head[:-len(kind) - 1], f)
    by_fold = {names.fold(k): v for k, v in entries.items()}
    stems = {names.fold(cif_stem(c)) for c in cif_files}
    owners, written = {}, set()
    for run, f in present.items():
        entry = entries.get(f) or by_fold.get(names.fold(f))
        if entry is not None:
            owners[run] = entry
        elif names.fold(run) in stems:      # a deck without a record entry counts for the CIFs of its stem only:
            written.add(run)                # any other is replaced by the CIF the rule names so (1.1.6's rule)
    named = {}
    for run in sorted(owners):              # a CIF that wrote one of these decks runs under that name again
        mine = [c for c in cif_files if c not in named and names._owns(owners[run], c)]
        if len(mine) == 1 and names.fold(run) != names.fold(cif_stem(mine[0])):
            named[mine[0]] = run
    try:
        plan = names.plan(cif_files, key=cif_stem, owners=owners, written=written, explicit=explicit, named=named)
    except ValueError as exc:
        raise NamesRefused(str(exc))
    sizes = {}
    for row in plan.rows:
        sizes[row.key] = sizes.get(row.key, 0) + 1
    unrecorded = {names.fold(w) for w in written}
    notes = []
    for row in plan.rows:
        if row.run_name == row.name or row.why == names.WHY_USER:
            continue
        held = next((f for k, f in present.items() if names.fold(k) == row.key), None)
        if held is None:
            continue
        target = os.path.join(output_directory, held)
        new = os.path.join(output_directory, row.run_name + held[len(row.name):])
        entry = next((v for k, v in owners.items() if names.fold(k) == row.key), None)
        if entry is not None:
            source = os.path.normpath(os.path.join(output_directory, entry["source"]))
            notes.append(WRITTEN_FROM.format(target=target, a=source, b=row.path, new=new))
        elif row.key in unrecorded and sizes[row.key] > 1:
            notes.append(NOT_RECORDED.format(target=target, b=row.path, new=new))
    if plan.acted:
        for line in names.table(plan):
            ui.print(line)
    for line in notes:
        ui.print(line)
    return {row.path: row.run_name for row in plan.rows}


def detected_kinds(cif_directory, cif_setting=None):
    """``[(path, detected_kind(path))]`` for every CIF and magnetic CIF of a folder, in ``process_cifs``' order."""
    cif_files = cif_files_in(cif_directory)
    return [(cif_file, detected_kind(cif_file, cif_setting)) for cif_file in cif_files]


def vacuum_words(widths, axes):
    """The vacuum in words: "18.3 Å of vacuum along c"; with several axes the narrowest, "at least 6.5 Å of vacuum
    along b and c"."""
    width = min(widths["abc".index(x)] for x in axes)
    where = axes[0] if len(axes) == 1 else ", ".join(axes[:-1]) + " and " + axes[-1]
    return f"{'' if len(axes) == 1 else 'at least '}{width:.1f} Å of vacuum along {where}"


def writer_exact(kind, angles, vacuum_axes=None):
    """Whether ``create_d12_file`` writes a kind's deck from a cell as it is, every distance right: a molecule's
    positions are fraction x (a, b, c) (``low_dim_whole_cartesian``) and a chain's y and z too, so MOLECULE and POLYMER
    need alpha = beta = gamma = 90°; a slab's x and y are fractional and its z is c x z (``slab_cartesian_z``), so SLAB
    needs alpha = beta = 90°; within 1e-6°. ``vacuum_axes``: the letters of the cell's vacuum axes when the cell has
    the vacuum of the kind (then a slab's must be c, a chain's b and c), None when it has not."""
    right = [abs(float(x) - 90.0) <= 1e-6 for x in angles]
    if kind == "MOLECULE":
        return all(right)
    if kind == "SLAB":
        return right[0] and right[1] and vacuum_axes in (None, ["c"])
    if kind == "POLYMER":
        return all(right) and vacuum_axes in (None, ["b", "c"])
    return True


def _orient_unwrap(numbers, options, said):
    """How the turn makes a molecule's or chain's atoms whole across a cell face: ``mace.core.whole`` at the rejoin
    setting the deck writer reads (options' rejoin and rejoin_margin, else MACE_REJOIN, the folder file, touching), as
    GUI Setup passes it; its lines, as the writer words them, go to ``said``."""
    from ase.data import covalent_radii
    from mace.core.whole import CONTACT_PAD, whole
    from mace.utils.folder_settings import rejoin_setting
    rejoin, margin = rejoin_setting(options.get("rejoin"), options.get("rejoin_margin"))
    radii = [float(covalent_radii[int(z)]) for z in numbers]

    def unwrap(cell, cart, axes):
        axes = set(axes)
        got = whole(cell, cart, tuple(i not in axes for i in range(3)), radii, rejoin=rejoin,
                    contact_pad=CONTACT_PAD if margin is None else margin)
        for text in (got.joined, got.far, got.note):
            said.extend(line for line in (text or "").splitlines() if line not in said)
        return np.asarray(got.positions, float)
    return unwrap


def deck_cell(cif_file, kind, options, found=None, said=None):
    """The atoms of the cell a SLAB, POLYMER or MOLECULE deck is written from when the writer cannot take the CIF's
    cell as it is (``writer_exact``), else None: the CIF goes through as it is, its symmetry and all. ``found``: the
    CIF's ``detected_kind`` when the kind was detected, None when it was typed (the question, an options file or
    --dimensionality). The turn is GUI Setup's, ``mace.codes.crystal.orient.standardize_for_dim`` with its margin
    (``DIM_GAP``) and the 5 Å rule, a rigid motion: the cell's own vacuum decides the axes when it has the vacuum of
    the kind, else (a typed kind) the writer's do, a slab's a and b, a chain's a. The lines the turn has about atoms
    joined across a face go to ``said``. Raises ``orient.OrientError`` with the orienter's sentence when it cannot
    turn the cell."""
    if kind not in _TURN_WORDS:
        return None
    setting = options.get("cif_setting") or None
    try:
        atoms = _cif_atoms(cif_file, setting)
    except Exception:  # boundary: a CIF the reader cannot read goes on as it is; its own error comes at its deck
        return None
    axes = (found or detected_kind(cif_file, setting))[2]
    fits = axes if len(axes) == 3 - _KIND_N[kind] else None
    if writer_exact(kind, atoms.cell.cellpar()[3:], fits):
        return None
    from mace.codes.crystal import orient
    from mace.core.dimensionality import pbc_for
    pbc = (True, True, True) if fits is not None or kind == "MOLECULE" else pbc_for(_KIND_N[kind])
    unwrap = (_orient_unwrap(atoms.numbers, options, [] if said is None else said)
              if kind in ("MOLECULE", "POLYMER") else None)
    got = orient.standardize_for_dim(atoms.numbers, atoms.positions, atoms.cell.array, pbc, kind, gap=orient.DIM_GAP,
                                     unwrap=unwrap)
    turned = atoms.copy()
    turned.set_cell(got["cell"])
    turned.set_positions(got["cart"])
    turned.pbc = True
    return turned


def _write_p1(atoms, folder, cif_file):
    """``atoms`` as a P1 CIF ``<folder>/<the CIF's stem>.cif`` (``ase.io.write``), read back as any CIF is."""
    import ase.io
    from ase import Atoms
    path = os.path.join(folder, os.path.splitext(os.path.basename(cif_file))[0] + ".cif")
    ase.io.write(path, Atoms(numbers=atoms.numbers, cell=atoms.cell, positions=atoms.positions, pbc=True),
                 format="cif")
    return path


def process_cifs(cif_directory, options, output_directory=None, interactive=None, ask_group1=False, explicit=None,
                 preview=False, asked=None):
    """
    Process all CIF files in a directory

    Args:
        cif_directory (str): Directory containing CIF files
        options (dict): Calculation options
        output_directory (str, optional): Output directory for D12 files
        interactive (bool, optional): may the user be asked anything
            (default: only when stdin is a terminal); batch mode passes False
        ask_group1 (bool, optional): the settings were answered on the
            custom path (create_d12_file's question for a slab off its
            layer group's origin)
        explicit (dict, optional): {resolved CIF: deck stem} (--name)
        preview (bool, optional): print the deck each CIF would write
            (--preview) and write nothing
        asked (dict, optional): each CIF as it was when the questions began
            (mace convert with questions; asked_of, file_change)

    Returns:
        tuple: (decks written, CIF files found)

    Two CIFs of one stem are named apart (``plan_decks``). An output folder
    the user named (not the CIFs' own, not a folder MACE stages for itself)
    keeps the record of which CIF wrote each deck (``mace.core.names``).
    """
    from mace.core import names
    recorded = (output_directory is not None
                and os.path.abspath(output_directory) != os.path.abspath(cif_directory)
                and not names.is_stage(cif_directory))
    if output_directory is None:
        output_directory = cif_directory
    from mace.utils import read_as      # Read as... (cif_setting): imported when decks are written, not for --help

    if not os.path.exists(output_directory) and not preview:
        os.makedirs(output_directory)

    # Find all CIF files (and magnetic CIFs, .mcif: their spins become ATOMSPIN)
    cif_files = cif_files_in(cif_directory)

    if not cif_files:
        ui.print(f"No CIF files found in {cif_directory}")
        return 0, 0

    ui.print(f"Found {len(cif_files)} CIF file{'' if len(cif_files) == 1 else 's'} to process")
    run_names = plan_decks(cif_files, output_directory, recorded, options, explicit)
    if preview:
        for cif_file in cif_files:
            change, refusal, warning = file_change(cif_file, options, asked)
            if refusal:
                ui.err(refusal)
                continue
            if warning:
                ui.warn(warning)
            kind = (change[1] if change else options.get("dimensionality")
                    or detected_kind(cif_file, options.get("cif_setting"))[0])
            ui.print(f"Would write: {os.path.join(output_directory, deck_name(run_names[cif_file], kind, options))}")
        return 0, len(cif_files)
    # (a file that changed during the questions is checked at its own deck: the others are written)
    _check_atomspin_sites([f for f in cif_files if f not in (asked or {}) or content_mark(f) == asked[f][0]], options)
    from mace.codes.crystal import handoff_in

    # Process each CIF file
    written = refused = 0
    moved = []
    notes_said = set()
    for cif_file in cif_files:
        base_name = run_names[cif_file]

        # A file that changed while the questions were open is written for what it is now when the answers still
        # apply, else it is this file's error
        change, refusal, warning = file_change(cif_file, options, asked)
        if refusal:
            ui.err(refusal)
            refused += 1
            continue
        if warning:
            ui.warn(warning)

        begun = content_mark(cif_file) if asked else None

        # This file's kind: the one given (the question, an options file, --dimensionality), else the one its vacuum
        # shows (detected_kind); a cell the writer cannot take as it is is turned for the deck (deck_cell)
        given = None if change else options.get("dimensionality")
        found = None if given else detected_kind(cif_file, options.get("cif_setting"))
        dimensionality = given or found[0]
        said, refusal, note = [], None, None
        try:
            turned = deck_cell(cif_file, dimensionality, options, found, said)
        except Exception as e:  # boundary: the orienter's refusal (OrientError): a note, or this file's error
            turned, refusal = None, str(e).rstrip(".")
            if found is not None:
                dimensionality = "CRYSTAL"        # a detected kind the cell cannot be turned for: 3D, as 1.1.6
        name = os.path.basename(cif_file)
        if found is not None and found[0] != "CRYSTAL":
            n = _KIND_N[found[0]]
            if refusal:
                note = f"Note: {name}: {refusal}; converted as 3D (--dimensionality {n} after reorienting the cell)."
            else:
                done = f"{_TURN_WORDS[found[0]]} (every distance kept) and " if turned is not None else ""
                note = (f"Note: {name} has {vacuum_words(found[1], found[2])}: {done}written as a "
                        f"{_KIND_WORDS[found[0]]} (--dimensionality 3 writes a 3D crystal).")
        elif turned is not None:
            note = (f"Note: {name}: {_TURN_WORDS[dimensionality]} (every distance kept) for its "
                    f"{_KIND_WORDS[dimensionality]} deck.")

        # Generate output filename
        calc_type = options["calculation_type"]
        _warn_preopt_geometry(cif_file, calc_type)
        output_name = deck_name(base_name, dimensionality, options)
        output_file = os.path.join(output_directory, output_name)
        if os.path.exists(output_file):
            ui.warn(f"{output_name} already exists; it is replaced by the new deck")

        spin_dir = turn_dir = None
        try:
            ui.print(f"Processing {cif_file}...")
            for line in said + ([note] if note else []):
                ui.print(line)
            if refusal and given:
                raise SpinRefused(refusal)
            file_options = options if given else dict(options, dimensionality=dimensionality)
            source = cif_file
            if turned is not None:
                # the turned cell in P1, read as Setup's turned CIF is; the starting spins' cell is the turned one too
                import tempfile
                turn_dir = tempfile.mkdtemp(prefix="mace-orient-")
                source = _write_p1(turned, turn_dir, cif_file)
            if turned is not None or cif_file.lower().endswith(".mcif") or options.get(ATOMSPIN_KEY):
                _say_missing(cif_file)

            # Starting spins (--atomspin, a magnetic CIF): the CIF in the symmetry the spins allow, which the
            # rest reads in CIF symmetry mode (one path with the hand-off from another code, handoff_in)
            spin = None
            if cif_file.lower().endswith(".mcif") or options.get(ATOMSPIN_KEY) not in (None, "none", {}):
                import tempfile
                spin_dir = tempfile.mkdtemp(prefix="mace-atomspin-")
                spin = _spin_cell(cif_file, file_options, spin_dir, turned)
            if spin is not None:
                file_options = dict(file_options)
                if options["symmetry_handling"] != "P1":
                    file_options.update(symmetry_handling="CIF", write_only_unique=True)
                for note in spin.notes:
                    ui.print(note)
            if spin is not None and options.get("_magnetic_lock"):    # a magnetic study's ordering with a net moment
                file_options = __import__("mace.magnetic.crystal", fromlist=["spin_lock"]).spin_lock(
                    cif_file, spin, file_options, options["_magnetic_lock"])

            # Read as... (cif_setting): the setting the CIF's coordinates are in, named by the user; the two
            # origins of a group are origin_setting's (one path), every other setting goes to the reader
            forced = read_as.given(file_options)
            origin = None
            if forced is not None:
                try:
                    if spin is not None:
                        raise read_as.ReadAsRefused(f"{read_as.KEY} and starting spins (atomspin or a magnetic "
                                                    f"CIF) cannot be used together yet; give one of them")
                    number, hall = read_as.entry(cif_file, forced)
                except read_as.ReadAsRefused as e:
                    raise SpinRefused(str(e))
                origin = read_as.origin_setting(number, hall)
                if origin is not None:
                    have = str(file_options.get("origin_setting") or "AUTO").upper()
                    if have not in ("AUTO", "0 0 0", origin):
                        raise SpinRefused(read_as.BOTH_ORIGINS.format(value=forced, origin=have))
                    try:                # the reader's check of the atoms first (two atoms too close), as every route
                        read_as.read_atoms(cif_file, forced)
                    except ValueError as e:
                        raise SpinRefused(f"read as {read_as.name(number, hall)}: {e}")
                    file_options = dict(file_options, origin_setting=origin)

            # Parse CIF file
            try:
                cif_data = parse_cif(source if spin is None else str(spin.cif_path), interactive=interactive,
                                     cif_setting=(str(hall) if forced is not None and origin is None
                                                  and source == cif_file else None))
            except _reader_refusal() as e:
                if forced is None:
                    raise
                raise SpinRefused(f"read as {read_as.name(number, hall)}: {e}")
            if spin is not None:
                cif_data["name"] = base_name

            # An explicit origin_setting says which origin the CIF uses
            cif_data = apply_origin_setting(cif_data, file_options)
            if forced is not None:
                ui.print(read_as.LINE.format(name=read_as.name(number, hall), value=forced,
                                             n=len(cif_data["symbols"])))

            # The setting CRYSTAL reads from the group's number: a cell in another one is moved into it
            _reader_notes()      # said once by the reader itself (folder_settings.note); nothing left over for the next file
            cif_data = deck_setting_step(cif_data, file_options, cif_file, own_cif=spin is not None)
            if cif_data.get("setting_notice"):
                moved.append(os.path.basename(cif_file))
            # Below three dimensions: every atom of the cell, for a deck without symmetry and for the checks
            # of a layer or rod group
            whole_cell = None
            if str(dimensionality).upper() in ("SLAB", "POLYMER", "MOLECULE"):
                whole_cell = dict(expand_to_p1(cif_data, file_options))
                whole_cell["atomic_numbers"], whole_cell["positions"] = cell_atoms_of(whole_cell)
                whole_cell["symbols"] = list(whole_cell["symbols"])
            # a molecule's deck in its point group above 1: the space group lines below are not about it
            point_group = (molecule_deck_group(whole_cell, file_options, spin is not None)
                           if str(dimensionality).upper() == "MOLECULE" else 1)
            point_group = point_group if point_group > 1 else None

            # Apply symmetry handling
            if file_options["symmetry_handling"] == "P1":
                # If P1 symmetry requested, write every atom of the cell the
                # symmetrized deck would describe, then override the spacegroup
                cif_data = expand_to_p1(cif_data, file_options)
                cif_data["spacegroup"] = 1
                ui.print("Using P1 symmetry (no symmetry operations, all atoms explicit)")
            elif file_options["symmetry_handling"] == "SPGLIB":
                # If spglib symmetry requested and reduction is enabled.
                # Without spglib the function falls back to the CIF's own
                # _atom_site_ records (asymmetric unit per the CIF spec) —
                # never write the expanded cell under a declared space group.
                if file_options.get("reduce_to_asymmetric", True):
                    ui.print("\nPerforming symmetry analysis with verification...")
                    tolerance = file_options.get("symmetry_tolerance", 1e-5)
                    validate_symmetry = file_options.get("validate_symmetry", False)
                    cif_data = verify_and_reduce_to_asymmetric_unit(
                        cif_data, tolerance, validate_symmetry,
                        interactive=interactive, point_group=point_group,
                    )
            elif file_options["symmetry_handling"] == "CIF":
                # For CIF symmetry, optionally reduce to unique atoms based on user preference
                if file_options.get("write_only_unique", True):
                    if SPGLIB_AVAILABLE:
                        ui.print(
                            "\nUsing CIF symmetry - verifying with spglib and reducing to asymmetric unit..."
                        )
                        tolerance = file_options.get("symmetry_tolerance", 1e-5)
                        validate_symmetry = file_options.get("validate_symmetry", False)
                        cif_data = verify_and_reduce_to_asymmetric_unit(
                            cif_data, tolerance, validate_symmetry,
                            interactive=interactive, own_cif=spin is not None, point_group=point_group,
                        )
                    else:
                        ui.warn(
                            "spglib not available - falling back to the CIF's own atom records."
                        )
                        ui.print(
                            "Install spglib for full asymmetric-unit verification: pip install spglib"
                        )
                        # no-spglib path inside falls back to the CIF's raw
                        # _atom_site_ records (the asymmetric unit per spec)
                        cif_data = verify_and_reduce_to_asymmetric_unit(
                            cif_data, interactive=interactive
                        )
                else:
                    ui.print("Using CIF symmetry but writing all atoms explicitly")

            if cif_data.get("setting_refusal") and str(dimensionality).upper() == "CRYSTAL":
                raise SettingRefused(cif_data["setting_refusal"])
            if whole_cell is not None:
                kind = group1_deck(file_options)
                if kind and len(cif_data["atomic_numbers"]) < len(whole_cell["atomic_numbers"]):
                    # the symmetry step kept one atom per orbit, and a deck in group 1 generates none
                    cif_data = dict(whole_cell, spacegroup=1)
                    if point_group is None:     # else create_d12_file writes the molecule's group and says so
                        ui.print(GROUP1_EVERY_ATOM.format(kind=kind, group=_GROUP1_WORD[kind]))
                cif_data = dict(cif_data, cell_atoms=cell_atoms_of(whole_cell), cell_symbols=list(whole_cell["symbols"]),
                                starting_spins=spin is not None)
            # Create D12 file - a refused deck was never written, so do not
            # report it as created
            if not create_d12_file(cif_data, output_file, file_options,
                                   interactive=interactive, ask_group1=ask_group1):
                continue
            if spin is not None and spin.atomspin:
                try:
                    text = handoff_in.with_atomspin(Path(output_file), spin, file_options["dimensionality"])
                except ValueError as e:
                    os.remove(output_file)
                    raise SpinRefused(str(e))
                with open(output_file, "w") as f:
                    f.write(text)

            ui.ok(f"Created {output_file}")
            if begun is not None and content_mark(cif_file) != begun:
                ui.warn(f"{os.path.basename(cif_file)} changed while its own questions were open; its deck is written "
                        f"for the file as it was. Run mace convert again.")
            menu_nav.note_written(output_file)
            written += 1
            if recorded:
                note = names.record.write(output_directory, {output_name: cif_file})
                if note and note not in notes_said:
                    notes_said.add(note)
                    ui.print(note)

        except SpinRefused as e:
            # a refused file (an unreadable magnetic CIF, a spin problem) is this file's error: the folder goes on
            text = str(e)
            name = os.path.basename(cif_file)
            ui.err(text if text.startswith(name + ": ") else f"{name}: {text}")
            refused += 1
            continue
        except Exception as e:
            ui.err(f"Error processing {cif_file}: {e}")
            continue
        finally:
            for folder in (spin_dir, turn_dir):
                if folder is not None:
                    import shutil
                    shutil.rmtree(folder, ignore_errors=True)

    if moved:
        ui.print(SETTING_SUMMARY.format(n=len(moved), total=len(cif_files), names=", ".join(sorted(moved))))
    if refused and not written:
        raise NoneWritten(f"No D12 file was written for the {len(cif_files)} CIF file(s) in {cif_directory}.")
    return written, len(cif_files)


# CRYSTAL23 aborts any DFTD3 block on plain wB97X (zero, BJ or FUNC parameters
# all end in "SETFUNCPAR functional name unknown"); its D3 form is the separate
# wB97X-D3 keyword (range separation 0.25, D3 with zero damping). The writer
# used to drop use_dispersion there silently; now it refuses.
WB97X_D3_REFUSAL = ("wB97X takes no D3 correction in CRYSTAL23 (any DFTD3 block aborts). "
                    "Choose wB97X-D3, CRYSTAL's own ωB97X-D3 functional, or turn dispersion off.")


def d3_refusal(options):
    """The refusal text for an options set asking D3 on plain wB97X, else None."""
    if (options.get("method") == "DFT" and options.get("use_dispersion")
            and str(options.get("dft_functional") or "").strip().upper() == "WB97X"):
        return WB97X_D3_REFUSAL
    return None


def print_summary(options, detected=None, magnetic=None):
    """Print a summary of the selected options. ``detected``: the folder's ``detected_kinds`` when the options
    leave the dimensionality to each file. ``magnetic``: the Magnetic order line, only when an order is set."""
    ui.print("\n--- Selected Options Summary ---")

    # Method and functional
    if options.get("method") == "HF":
        ui.print(f"Method: Hartree-Fock ({options.get('hf_method', 'RHF')})")
    else:
        functional = options.get("dft_functional", "")
        if options.get("use_dispersion") and "-D3" not in functional and "3C" not in functional:
            functional += "-D3"
        ui.print(f"Method: DFT")
        ui.print(f"Functional: {functional}")

    # Basic settings
    from .d12_interactive import DIMENSIONALITY_SHOWN, dimensionality_line   # the menu's wording (3D (bulk): CRYSTAL)
    dim = options.get("dimensionality")
    kinds = {dim} if dim or detected is None else {found[0] for _, found in detected}
    if dim or detected is None:
        dim = dim or "CRYSTAL"
        ui.print(f"Dimensionality: {DIMENSIONALITY_SHOWN.get(dim, dim)}")
    else:
        ui.print(f"Dimensionality: {dimensionality_line([found[0] for _, found in detected])}")
        if len(kinds) > 1:
            for path, (kind, widths, axes) in detected:
                if kind != "CRYSTAL":
                    label = DIMENSIONALITY_SHOWN[kind].rsplit(": ", 1)[0]
                    ui.print(f"{os.path.basename(path)}: {label}, {vacuum_words(widths, axes)}")
    if options.get("layer_group") is not None:
        ui.print(f"Layer group (Appendix A.2): {options['layer_group']}")
    if options.get("rod_group") is not None:
        ui.print(f"Rod group (Appendix A.3): {options['rod_group']}")
    slabcut = options.get("slabcut")
    if isinstance(slabcut, dict):
        miller = " ".join(str(v) for v in slabcut.get("miller", []))
        if slabcut.get("probe"):
            ui.print(f"SLABCUT: probe run (SLABINFO {miller} + TESTGEOM)")
        else:
            ui.print(
                f"SLABCUT: ({miller}), ISUP {slabcut.get('isup')}, "
                f"{slabcut.get('nlayers')} layers"
            )
    ui.print(f"Calculation type: {options.get('calculation_type', 'SP')}")
    if options.get("calculation_type") == "OPT":
        ui.print(f"Optimization type: {describe_opt_type(options.get('optimization_type', 'FULLOPTG'))}")

    # Symmetry settings
    ui.print(f"Symmetry handling: {options.get('symmetry_handling', 'CIF')}")
    if str(options.get("nonstandard_setting") or "STANDARDIZE").upper() != "STANDARDIZE":
        ui.print(f"Non-standard setting: {str(options['nonstandard_setting']).upper()}")
    if options.get("cif_setting") not in (None, ""):
        ui.print(f"Setting the CIF's coordinates are in: {options['cif_setting']} (every file of the batch)")
    kinds = {str(k).upper() for k in kinds}
    if "MOLECULE" in kinds:
        if options.get("point_group") is not None:
            ui.print(f"Point group: {options['point_group']} (named)")
        elif str(options.get("low_dim_symmetry") or "AUTO").upper() != "AUTO":
            ui.print(f"Symmetry of the molecule: {str(options['low_dim_symmetry']).upper()}")
    if ("POLYMER" in kinds and options.get("rod_group") is None
            and str(options.get("low_dim_symmetry") or "NONE").upper() != "NONE"):
        ui.print(f"Symmetry of the chain: {str(options['low_dim_symmetry']).upper()}")
    if ("POLYMER" in kinds
            and str(options.get("freq_rod_group") or "NONE").upper() != "NONE"):
        ui.print(f"A chain's frequency deck: freq_rod_group {str(options['freq_rod_group']).upper()}")
    if options.get("symmetry_handling") == "SPGLIB":
        ui.print(f"  - Tolerance: {options.get('symmetry_tolerance', 1e-5)}")
        ui.print(f"  - Reduce to asymmetric: {'Yes' if options.get('reduce_to_asymmetric') else 'No'}")

    # Basis set
    ui.print(f"Basis set type: {options.get('basis_set_type', 'INTERNAL')}")
    ui.print(f"Basis set: {options.get('basis_set', 'N/A')}")

    # Additional settings
    if options.get("method") == "DFT":
        ui.print(f"DFT grid: {options.get('dft_grid', default_grid_for(options.get('dft_functional')))}")
    ui.print(f"Spin polarized: {'Yes' if options.get('is_spin_polarized') else 'No'}")
    if magnetic:
        ui.print(magnetic)
    if options.get("use_smearing"):
        ui.print(f"Fermi smearing: Yes (width={options.get('smearing_width', 0.01)})")

    # Tolerances
    if "tolerances" in options:
        ui.print(f"Tolerances:")
        for key, value in options["tolerances"].items():
            ui.print(f"  - {key}: {value}")

    # SCF settings
    ui.print(f"SCF method: {options.get('scf_method', 'DIIS')}")
    ui.print(f"SCF maxcycle: {options.get('scf_maxcycle', 800)}")
    ui.print(f"FMIXING: {options.get('fmixing', 30)}%")

    ui.print("-------------------------------\n")


def _refuse_magnetic(text):
    """A refusal of Magnetic order's flags (MAG-SPEC 6.1): one line on stderr, exit status 2."""
    if text:
        ui.err(f"mace convert: {text}")
        sys.exit(2)


def _magnetic_request(magnetic_order, args, options, magnetic, typed):
    """The request of a run once its options are known: the typed flags over the options' magnetic keys, else the
    question's answer (asked here under --batch only for --magnetic-order ask); its saved keys join the options
    (MAG-SPEC 6.1: Not set saves none). The conflicts with the options are refused first."""
    _refuse_magnetic(magnetic_order.refusal(args, options))
    req = magnetic.get("request") if magnetic.get("asked") else magnetic_order.request(args, options)
    if req == "ask" and not magnetic.get("asked"):
        magnetic_order.question(args.cif_dir, magnetic, always=True)()
        req = magnetic.get("request")
    if req is not None and not isinstance(req, str):
        options.update(req.saved("_")[0])
    return req


def _magnetic_change(cif_file, options, asked, req):
    """A CIF that changed during the questions of a run with an order set. The orderings follow from the kind, and
    their numbers and names, like atom numbers, are those of the file as it was: nothing is written (exit status 2).
    Moments by site label, a k-point mesh or a phonon supercell: one warning."""
    from mace.codes import schema
    change, refusal, warning = file_change(cif_file, options, asked)
    again = "Run mace convert again."
    if change:
        _refuse_magnetic(KIND_CHANGED.format(name=os.path.basename(cif_file), old=_kind_text(change[0]),
                                             new=_kind_text(change[1]))
                         + f", and the magnetic order was set for the file as it was. {again}")
    _refuse_magnetic(refusal)
    if cif_file not in asked or content_mark(cif_file) == asked[cif_file][0]:
        return
    told = CHANGED.format(name=os.path.basename(cif_file))
    moments = req.moments or {}
    if isinstance(req.pick, tuple) and req.pick:
        _refuse_magnetic(f"{told}, and the orderings were picked from the list of the file as it was. {again}")
    if any(isinstance(key, int) for key in moments):
        _refuse_magnetic(f"{told}, and {ATOM_NUMBERS_OLD}. {again}")
    if warning:
        ui.warn(warning)
    if set(moments) - set(schema._SYMBOLS):
        ui.warn(f"{told}; its decks use the moments by site label you gave for the file as it was.")


def _convert_magnetic(magnetic_order, args, options, magnetic):
    """The decks of a run with an order set: one structure (``magnetic_order.convert``) or a folder
    (``convert_folder``); --magnetic-list prints and writes nothing. A refusal: exit status 2. A file that cannot be
    read is named and left out; when no file can be read, exit status 1."""
    from mace.magnetic import cli as magnetic_cli, study as magnetic_study
    req = magnetic["request"]
    files = magnetic_order.files(args.cif_dir)
    out = args.output_dir or args.cif_dir
    listing = bool(getattr(args, "magnetic_list", False))
    interactive = not args.batch
    unread = []
    try:
        if len(files) == 1:
            got = magnetic_order.convert(files[0], req, options, out, interactive=interactive, list_only=listing,
                                         asked=bool(magnetic.get("asked")), unread=unread)
            if got["plain"] and not listing:
                process_cifs(args.cif_dir, dict(options, is_spin_polarized=False, spin_polarized=False),
                             args.output_dir, interactive=interactive)
        elif files:
            magnetic_order.convert_folder(files, req, options, out, interactive=interactive, list_only=listing,
                                          unread=unread)
        else:
            ui.print(f"No CIF files found in {args.cif_dir}")
    except (magnetic_study.Refused, magnetic_study.PickNeeded, magnetic_cli.FolderPickNeeded) as e:
        _refuse_magnetic(str(e))
    except SpinRefused as e:
        ui.err(str(e))
        sys.exit(2)
    if files and len(unread) == len(files):
        ui.err(f"No D12 file was written for the {len(files)} CIF file(s) in {args.cif_dir}.")
        sys.exit(1)


def main():
    """Main function to run the script"""
    parser = argparse.ArgumentParser(
        formatter_class=helpfmt.MaceHelpFormatter,
        description="""\
Convert CIF files to D12 input files for CRYSTAL23.

The .cif files are read from a DIRECTORY (--cif-dir, default: the current
directory), not individual file arguments. Functional, basis set and
calculation settings are chosen interactively, or loaded from a saved
options file with --batch.""",
        epilog="""\
Examples:
  %(prog)s
      # the CIF files here, asking for the settings
  %(prog)s --cif-dir cifs/ --output-dir decks/
  %(prog)s --cif-dir cifs/ --save-options
      # also save the answers (cif2d12_options.json)
  %(prog)s --cif-dir more_cifs/ --batch
      # convert with the saved answers, no questions
  %(prog)s --cif-dir . --save-options --options-file myopts.json
  %(prog)s --cif-dir . --batch --options-file myopts.json

Every multi-word flag also reads with underscores in place of its hyphens.
Running with no arguments starts the interactive converter.""",
    )
    parser.add_argument(
        "--cif-dir", type=str, default="./", metavar="DIR", help="Directory containing CIF files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        metavar="DIR",
        help="Output directory for D12 files (default: same as CIF directory)",
    )
    parser.add_argument(
        "--name", action="append", default=[], metavar="FILE=NAME",
        help="Name the deck of the CIF FILE NAME_<dimensionality>_... (repeat for more CIFs; default: none)"
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Print the deck each CIF would write, by name, and write nothing"
    )
    parser.add_argument(
        "--batch", action="store_true", help="Run in batch mode using saved options"
    )
    parser.add_argument(
        "--save-options",
        action="store_true",
        help="Save options to file for batch mode",
    )
    parser.add_argument(
        "--options-file",
        type=str,
        default="cif2d12_options.json",
        metavar="FILE",
        help="File to save/load options for batch mode",
    )
    parser.add_argument(
        "--explain-defaults",
        action="store_true",
        help="Print the default settings the questions start from, then exit "
             "(nothing is asked or written)",
    )
    parser.add_argument("--dimensionality", type=int, choices=(0, 1, 2, 3), default=None,
                        help="periodic dimensions of the structure (default: detected from its vacuum)")
    # another code's inputs: mace convert --code NAME (mace takes the flag before this parser; run alone, refused).
    # The default code is codes.get's default, so the help imports no mace.core module (the registry alone).
    parser.add_argument(
        "--code", choices=(_others := (lambda c, default: [n for n in c.names() if n != default])(
            _codes := __import__("mace.codes", fromlist=["names"]),
            __import__("inspect").signature(_codes.get).parameters["name"].default)),
        action=type("OtherCode", (argparse.Action,), {"__call__": lambda self, p, ns, value, option=None: p.error(
            f"--code {value}: run mace convert --code {value}; this script writes CRYSTAL decks only")}),
        help="another code's inputs: " + "; ".join(
            (_codes.category_label(_codes.entry(n).category) + ": " if _codes.category_label(_codes.entry(n).category)
             else "") + f"{n} = {_codes.entry(n).display_name}"
            + (" (%s)" % ", ".join(_codes.entry(n).scope) if _codes.entry(n).scope else "")
            for n in _others)
        + "; their flags and questions: mace convert --code NAME --help")

    charged = parser.add_argument_group(
        "Charged systems", "CHEMOD / DOPING / SPIN; see mace/codes/crystal/d12/README.md")
    charged.add_argument("--ion-charges", choices=["auto"],
                         help="find known ions (Li+, FSI-, ...) by connectivity and give them "
                              "their formal charges")
    charged.add_argument("--net-charge", type=float, metavar="Q",
                         help="net charge (default: the sum of the ions found)")
    charged.add_argument("--site-states", metavar="JSON",
                         help='JSON or JSON file: [{"atom": 1, "shell_charges": [...]}]')
    charged.add_argument("--fragment-bond-scale", type=float, metavar="X",
                         help="bond when distance < scale x covalent radii sum (default 1.15)")
    charged.add_argument("--chemod", choices=["auto", "yes", "no"],
                         help="write CHEMOD (default auto)")
    charged.add_argument("--spinlock", type=int, metavar="N",
                         help="nalpha-nbeta for an odd electron count")
    charged.add_argument("--spinlock-cycles", type=int, metavar="N", help="SCF cycles the SPINLOCK holds")
    charged.add_argument("--atomspin", action="append", metavar="SITE=SPIN",
                         help="starting spin (ATOMSPIN) per CIF site label or element: 1 alpha, -1 beta, 0; one "
                              "pair per flag or comma-joined (Ni1=1,Ni2=-1); the deck keeps the symmetry the "
                              "spins allow; none turns a magnetic CIF's (.mcif) spins off")
    from mace.magnetic import cli as magnetic_cli       # the flags of Magnetic order (MAG-SPEC 6.1), one declaration
    magnetic_cli.add_arguments(parser.add_argument_group("Magnetic order"))
    across = parser.add_argument_group(
        "Atoms across a cell boundary",
        "MOLECULE and POLYMER decks (default: the options file, then MACE_REJOIN)")
    across.add_argument("--rejoin", choices=["touching", "nearest", "off"],
                        help="atoms on the two sides of a cell boundary the deck does not repeat: "
                             "touching = joined only when bonded or in contact across it (default), "
                             "nearest = always joined, off = written as the file places them")
    across.add_argument("--rejoin-margin", type=float, metavar="LENGTH",
                        help="touching: in contact up to the two covalent radii plus this many "
                             "Angstrom (default 2.5)")

    settings = parser.add_argument_group(
        "A CIF in a non-standard setting",
        "3D decks (default: the options file, then standardize)")
    settings.add_argument("--nonstandard-setting", choices=["standardize", "refuse"],
                          help="a CIF in another setting, origin or axes of its space group than the one "
                               "CRYSTAL reads from the group's number: standardize = the deck is written in "
                               "the standard setting and the log says what changed (default), refuse = no "
                               "deck is written")
    settings.add_argument("--cif-setting", metavar="SETTING",
                          help="read a CIF without symmetry operators in this setting of its space group instead "
                               "of the one the file names: standard, a choice code (cab, b2, ...), origin1, "
                               "origin2, hexagonal or rhombohedral (default: the options file, then as the file "
                               "says); the atoms are built again from the file's records")

    low_dim = parser.add_argument_group(
        "The symmetry of a molecule or chain",
        "MOLECULE decks (default: the options file, then auto) and POLYMER decks (then none)")
    low_dim.add_argument("--low-dim-symmetry", choices=["auto", "none"],
                         help="auto = a closed-shell molecule or chain whose symmetry is exact is written in the "
                              "point or rod group MACE finds: only the symmetry-unique atoms, moved onto CRYSTAL's "
                              "axes for that group, and the log names the group and the move (a chain's frequency "
                              "deck stays in rod group 1); none = every atom where the file has it, in point or "
                              "rod group 1")
    low_dim.add_argument("--point-group", type=int, metavar="N",
                         help="write a MOLECULE deck in CRYSTAL's point group N (1-47, manual Appendix A.4); "
                              "refused when the molecule does not have that symmetry")
    low_dim.add_argument("--layer-group", type=int, metavar="N",
                         help="write a SLAB deck in CRYSTAL's layer group N (1-80, manual Appendix A.2; 1 lists "
                              "every atom); refused when the slab is not on that group's axes")
    low_dim.add_argument("--rod-group", type=int, metavar="N",
                         help="write a POLYMER deck in CRYSTAL's rod group N (1-99, manual Appendix A.3)")
    low_dim.add_argument("--freq-rod-group", choices=["none", "keep"],
                         help="a chain's FREQ deck: none = rod group 1 with every atom (default; CRYSTAL23 gave "
                              "wrong modes in rod groups with a screw axis), keep = the chain's rod group")

    from mace.utils.folder_settings import both_spellings      # --cif-dir or --cif_dir (round 70 Q9 a)
    args = both_spellings(parser).parse_args()
    if args.preview and args.save_options:      # --preview writes nothing, an options file included
        parser.error("argument --preview: not allowed with argument --save-options")
    menu_nav.set_command("mace convert")
    from mace.core import names
    try:
        explicit = names.parse_names(args.name, cif_files_in(args.cif_dir))
    except ValueError as e:
        ui.err(f"mace convert: {e}")
        sys.exit(2)
    if args.explain_defaults:
        # the screen the questions start from, with this folder's functional and basis set (U-342); the
        # dimensionality is each CIF's, read when one is converted
        display_default_settings(scratch_defaults(), detected=[])
        return
    from mace.core.dimensionality import DIM_LABELS
    # --dimensionality names the kind of every file (saved with the options); else the options file's, else each
    # CIF's detected kind (detected_kind; never saved)
    given_kind = DIM_LABELS[args.dimensionality] if args.dimensionality is not None else None
    try:
        spins = parse_atomspin(args.atomspin) if args.atomspin else None
    except SpinRefused as e:
        ui.err(str(e))
        sys.exit(2)

    # Magnetic order (MAG-SPEC 6.1, 6.2): the typed flags are checked before anything is asked; the question is
    # the hook of the interactive questions; nothing more of mace.magnetic is read without an order
    from mace.magnetic import crystal as magnetic_order
    typed_order = magnetic_order.request(args)
    magnetic = {}
    if not args.batch:
        _refuse_magnetic(magnetic_order.refusal(args))

    try:
        import ase.io  # noqa: F401  (reads the CIF files)
    except ImportError:
        ui.err("mace convert needs ase to read CIF files: pip install ase "
               "(or conda install -c conda-forge ase)")
        sys.exit(1)

    asked = {}      # each CIF as it was when the questions began (asked_of)
    taken = {}      # which path of the questions was answered (get_calculation_options_new)
    if args.batch:
        # Load options from file; none saved yet is one line (U-319)
        if not os.path.isfile(resolve_d12_config_path(args.options_file)):
            where = "" if os.path.dirname(args.options_file) else " in this folder"
            ui.err(f"mace convert: --batch needs {args.options_file}{where} (run once without --batch to write it)")
            sys.exit(2)
        try:
            # an old $MACE_HOME/Crystal_d12/example_configs/<file> path reads the moved file
            with open(resolve_d12_config_path(args.options_file), "r") as f:
                options = config_to_cif_options(json.load(f))
            ui.print(f"Loaded options from {args.options_file}")
            refusal = d3_refusal(options)
            if refusal:
                ui.err(refusal)
                sys.exit(2)
            if given_kind:
                options["dimensionality"] = given_kind
            magnetic["request"] = _magnetic_request(magnetic_order, args, options, magnetic, typed_order)
            print_summary(options, None if options.get("dimensionality") else
                          detected_kinds(args.cif_dir, args.cif_setting or options.get("cif_setting")),
                          magnetic_order.summary_line(magnetic["request"]))
        except Exception as e:
            ui.err(f"Error loading options from {args.options_file}: {e}")
            ui.print("Please run the script without --batch to create options file first")
            # A non-zero status: the workflow executor and d12_from_config
            # only see the exit code, and carried on with no decks
            sys.exit(1)
    else:
        # Get options interactively
        ui.print("CIF to D12 Converter for CRYSTAL23")
        print("=" * 60)
        ui.print("Enhanced by Marcus Djokic")
        print("")
        found = None if given_kind else detected_kinds(args.cif_dir, args.cif_setting)
        asked = asked_of(args.cif_dir, args.cif_setting, found)
        try:
            cifs = cif_files_in(args.cif_dir)
            options = get_calculation_options_new(
                (lambda opts: deck_k_group(cifs[0], opts)) if len(cifs) == 1 else None,
                (lambda opts: deck_fixed_atoms_refusal(cifs[0], opts)) if len(cifs) == 1 else None,
                taken=taken, detected=None if found is None else [kind for _, (kind, _, _) in found],
                fixed={"dimensionality": given_kind} if given_kind else None,
                magnetic=(magnetic_order.question(args.cif_dir, magnetic, always=typed_order == "ask", kind=given_kind)
                          if typed_order in (None, "ask") else None))
        except EOFError:
            # stdin ran out (empty pipe, closed stdin) before the setup
            # questions were answered: one line, no traceback; --batch reads
            # the options file instead of asking, when there is one
            if os.path.isfile(resolve_d12_config_path(args.options_file)):
                ui.print(f"To convert with the options saved in {args.options_file}, add --batch "
                         f"(mace convert --batch --options-file {args.options_file}).")
            menu_nav.input_ended()
        magnetic["request"] = _magnetic_request(magnetic_order, args, options, magnetic, typed_order)
        # spin is known now: a Hartree-Fock default taken before it was asked is settled (round 74, H1)
        print_summary(resolve_hf_default(options), found, magnetic_order.summary_line(magnetic["request"]))

    # Charged-system flags override the options (file or answers)
    for key, value in (("ion_charges", args.ion_charges), ("net_charge", args.net_charge),
                       ("site_states", args.site_states),
                       ("fragment_bond_scale", args.fragment_bond_scale),
                       ("chemod", args.chemod), ("spinlock", args.spinlock),
                       ("spinlock_cycles", args.spinlock_cycles)):
        if value is not None:
            if key == "net_charge" and float(value).is_integer():
                value = int(value)
            if key == "site_states":
                from . import ion_charges as ic
                try:
                    value = ic.parse_site_states(value)
                except ic.IonChargeError as e:
                    ui.err(f"--site-states: {e}")
                    sys.exit(1)
            options[key] = value

    # What is joined across a cell boundary: the flags override the options (file or answers)
    for key, value in (("rejoin", args.rejoin), ("rejoin_margin", args.rejoin_margin)):
        if value is not None:
            options[key] = value

    # A CIF in a non-standard setting: the flag overrides the options (file or answers)
    if args.nonstandard_setting is not None:
        options["nonstandard_setting"] = args.nonstandard_setting.upper()
    if args.cif_setting is not None:
        options["cif_setting"] = args.cif_setting

    # The symmetry of a molecule: the flags override the options (file or answers)
    if args.low_dim_symmetry is not None:
        options["low_dim_symmetry"] = args.low_dim_symmetry.upper()
    if args.point_group is not None:
        options["point_group"] = args.point_group
    if args.freq_rod_group is not None:
        options["freq_rod_group"] = args.freq_rod_group.upper()
    # The group of a slab or chain deck: the flags override the options (file or answers)
    if args.layer_group is not None:
        options["layer_group"] = args.layer_group
    if args.rod_group is not None:
        options["rod_group"] = args.rod_group

    # Always ask about saving options (unless in batch mode, or --magnetic-list or --preview, which write nothing)
    if not args.batch and not getattr(args, "magnetic_list", False) and not args.preview:
        # the default file is read back by --batch in this folder; another one by --options-file
        later = ("in this folder" if args.options_file == "cif2d12_options.json"
                 else f"with --options-file {args.options_file}")
        try:
            save_options = yes_no_prompt(
                f"Save these options to {args.options_file}? Later --batch runs {later} use them.", "yes"
            )
        except EOFError:
            menu_nav.input_ended()          # one line, not a traceback (as at the questions before it)
        if save_options or args.save_options:
            menu_nav.stop_if_answers_refused()      # no saved answers after a refused one
            try:
                from .basis_library import portable_options
                with open(args.options_file, "w") as f:
                    # a bundled library is stored by name, not by this
                    # checkout's path, so the file works on another machine
                    json.dump(portable_options(options), f, indent=2)
                ui.ok(f"Saved options to {args.options_file}")
            except Exception as e:
                ui.err(f"Error saving options to {args.options_file}: {e}")

    # Batch mode never reads the terminal: symmetry is set by the options
    # file, and a question an interactive run would ask gets its default
    if args.batch and not SPGLIB_AVAILABLE and options.get("symmetry_handling") != "P1":
        ui.warn(
            "spglib is not installed: no spglib symmetry check or reduction - "
            "each deck is written from the CIF's own atom records "
            "(pip install spglib)."
        )
    # Without --batch the setup questions above were answered on stdin, a
    # terminal or a pipe, so the per-file questions are asked there too (as
    # in 1.1.1); a pipe that has run out gets the unattended choice.
    # the starting spins name sites of these CIFs: never saved with the options (they would not fit another CIF)
    if spins is not None:
        options[ATOMSPIN_KEY] = spins
        ui.print("Starting spins (ATOMSPIN): %s" % ("none" if spins == "none" else
                                                   ", ".join("%s=%d" % kv for kv in spins.items())))
    if magnetic.get("request") is not None and not isinstance(magnetic["request"], str):
        for cif_file in cif_files_in(args.cif_dir):
            _magnetic_change(cif_file, options, asked, magnetic["request"])
        _convert_magnetic(magnetic_order, args, options, magnetic)
        return
    try:
        written, found = process_cifs(args.cif_dir, options, args.output_dir,
                                      interactive=not args.batch, ask_group1=bool(taken.get("custom")),
                                      explicit=explicit, preview=args.preview, asked=asked)
    except SpinRefused as e:
        ui.err(str(e))
        sys.exit(2)
    except NamesRefused as e:
        ui.err(f"mace convert: {e}")
        sys.exit(2)
    if args.preview:
        return
    if found and not written:
        ui.err(f"No D12 file was written for the {found} CIF file(s) in "
               f"{args.cif_dir}.")
        sys.exit(1)


if __name__ == "__main__":
    main()
