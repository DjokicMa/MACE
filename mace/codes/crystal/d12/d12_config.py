#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D12 Configuration Management Module
============================================================
This module provides JSON-based configuration management for CRYSTAL D12 calculations.
It allows saving, loading, and applying configuration settings for various D12 calculation types.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group

Features:
    - Save D12 calculation settings to JSON files
    - Load settings from JSON files for batch processing
    - Support for all calculation types (SP, OPT, FREQ)
    - Validate configuration completeness and compatibility
    - Default configurations for common calculation types

Usage:
    # Save configuration to file
    save_d12_config(config_dict, "my_dft_opt_config.json")
    
    # Load configuration from file
    config = load_d12_config("my_dft_opt_config.json")
    
    # Get default configuration for a calculation type
    config = get_default_d12_config("standard_dft_opt")
"""

import json
import os
import re
import sys
from typing import Dict, Any, Optional, List, Union, Tuple
from pathlib import Path

try:
    from .d12_constants import functional_spelling, required_basis_for, scf_tolerances
except ImportError:  # imported from outside Crystal_d12

    from .d12_constants import functional_spelling, required_basis_for, scf_tolerances


def get_default_d12_configs() -> Dict[str, Dict[str, Any]]:
    """
    Get all default D12 configuration templates.
    
    Returns:
        dict: Dictionary of configuration templates
    """
    return {
        "standard_dft_opt": {
            "name": "standard_dft_opt",
            "description": "Standard DFT geometry optimization with B3LYP-D3",
            "calculation_type": "OPT",
            "optimization_type": "FULLOPTG",
            "method": "DFT",
            "functional": "B3LYP",
            "dispersion": True,
            "basis_set": "POB-TZVP-REV2",
            "basis_set_type": "INTERNAL",
            "dft_grid": "XLGRID",
            "tolerances": {
                "TOLINTEG": "7 7 7 7 14",
                "TOLDEE": 7
            },
            "optimization_settings": {
                "toldeg": 0.0003,
                "toldex": 0.0012,
                "toldee": 7,
                "maxcycle": 800
            },
            "scf_settings": {
                "method": "DIIS",
                "maxcycle": 800,
                "fmixing": 30
            },
            "spin_polarized": False
        },
        "high_accuracy_sp": {
            "name": "high_accuracy_sp",
            "description": "High-accuracy single point with HSE06-D3",
            "calculation_type": "SP",
            "method": "DFT",
            "functional": "HSE06",
            "dispersion": True,
            "basis_set": "POB-TZVP-REV2",
            "basis_set_type": "INTERNAL",
            "dft_grid": "XXLGRID",
            "tolerances": {
                "TOLINTEG": "9 9 9 11 38",
                "TOLDEE": 11
            },
            "scf_settings": {
                "method": "DIIS",
                "maxcycle": 1000,
                "fmixing": 20
            },
            "spin_polarized": False
        },
        "3c_composite": {
            "name": "3c_composite",
            "description": "Fast composite method with PBEH3C",
            "calculation_type": "OPT",
            "optimization_type": "FULLOPTG",
            "method": "DFT",
            "functional": "PBEH3C",
            "is_3c_method": True,
            "dispersion": False,
            # The basis a 3c method is defined on comes from the one table
            # that pairs them (d12_constants basis_requirements)
            "basis_set": required_basis_for("PBEH3C"),
            "basis_set_type": "INTERNAL",
            "dft_grid": None,
            "tolerances": {
                "TOLINTEG": "7 7 7 7 14",
                "TOLDEE": 7
            },
            "optimization_settings": {
                "toldeg": 0.0003,
                "toldex": 0.0012,
                "toldee": 7,
                "maxcycle": 800
            }
        },
        "freq_analysis": {
            "name": "freq_analysis",
            "description": "Vibrational frequency analysis with tight convergence",
            "calculation_type": "FREQ",
            "method": "DFT",
            "functional": "B3LYP",
            "dispersion": True,
            "basis_set": "POB-TZVP-REV2",
            "basis_set_type": "INTERNAL",
            "dft_grid": "XLGRID",
            "tolerances": {
                "TOLINTEG": "9 9 9 11 38",
                "TOLDEE": 11
            },
            "freq_settings": {
                "freq_mode": "FREQCALC",
                "intensities": True,
                "raman": False,
                "temprange": [20, 0, 400],
                "template": "raman_minimal"
            }
        },
        "surface_slab": {
            "name": "surface_slab",
            "description": "2D slab calculation for surfaces",
            "dimensionality": "SLAB",
            "calculation_type": "OPT",
            "optimization_type": "ATOMONLY",
            "method": "DFT",
            "functional": "PBE",
            "dispersion": True,
            "basis_set": "POB-DZVP-REV2",
            "basis_set_type": "INTERNAL",
            "dft_grid": "LGRID",
            "use_smearing": True,
            "smearing_width": 0.01
        },
        "metallic_system": {
            "name": "metallic_system",
            "description": "Settings optimized for metallic systems",
            "calculation_type": "OPT",
            "method": "DFT",
            "functional": "PBE",
            "dispersion": False,
            "basis_set": "POB-TZVP-REV2",
            "basis_set_type": "INTERNAL",
            "dft_grid": "XLGRID",
            "spin_polarized": True,
            "use_smearing": True,
            "smearing_width": 0.02,
            "scf_settings": {
                "method": "DIIS",
                "maxcycle": 1200,
                "fmixing": 15
            }
        },
        "quick_screen": {
            "name": "quick_screen",
            "description": "Fast screening calculations with minimal basis",
            "calculation_type": "SP",
            "method": "HF",
            # opt2d12 names the HF flavor here (RHF/UHF/HF3C/HFSOL3C)
            "functional": "RHF",
            "dispersion": False,
            "basis_set": "STO-3G",
            "basis_set_type": "INTERNAL",
            "dft_grid": None,
            "tolerances": {
                "TOLINTEG": "6 6 6 6 12",
                "TOLDEE": 6
            }
        }
    }


def save_d12_config(config: Dict[str, Any], filename: str, 
                    config_dir: Optional[str] = None) -> str:
    """
    Save D12 configuration to a JSON file.
    
    Args:
        config: Configuration dictionary
        filename: Output filename (will add .json if not present)
        config_dir: Directory to save config (default: ./d12_configs)
        
    Returns:
        str: Full path to saved configuration file
    """
    # Ensure filename has .json extension
    if not filename.endswith('.json'):
        filename += '.json'
    
    # Set default directory
    if config_dir is None:
        config_dir = os.path.join(os.getcwd(), 'd12_configs')
    
    # Create directory if it doesn't exist
    os.makedirs(config_dir, exist_ok=True)
    
    # Add metadata
    from .basis_library import portable_options
    config_with_meta = {
        "version": "1.0",
        "type": "d12_configuration",
        # a bundled basis library by name, so the file works elsewhere
        "configuration": portable_options(config)
    }
    
    # Full path
    filepath = os.path.join(config_dir, filename)
    
    # Save to file
    with open(filepath, 'w') as f:
        json.dump(config_with_meta, f, indent=2)
    
    print(f"Configuration saved to: {filepath}")
    return filepath


EXAMPLE_CONFIGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_configs")


def moved_example_config(name: str, example_dir: str = EXAMPLE_CONFIGS_DIR,
                         old_folder: str = "Crystal_d12") -> Optional[str]:
    """``example_dir/<file>`` for a configuration path that does not exist
    and names an ``example_configs/<file>``: a relative one (written against
    another working directory), or an absolute one in the layout before
    MACE 1.1.7 (``<checkout>/<old_folder>/example_configs/<file>``, e.g. a
    ``$MACE_HOME/Crystal_d12/example_configs/...`` path in a script). None
    when the path exists, when ``example_dir`` has no such file, and for
    any other path: no other path is reduced to its bare file name, which
    could load a different file."""
    if not name or os.path.exists(name):
        return None
    parts = os.path.normpath(str(name)).split(os.sep)
    if len(parts) < 2 or parts[-2] != "example_configs":
        return None
    if os.path.isabs(name) and (len(parts) < 3 or parts[-3] != old_folder):
        return None
    candidate = os.path.join(example_dir, parts[-1])
    return candidate if os.path.isfile(candidate) else None


def resolve_d12_config_path(name: str) -> str:
    """``name``, or this package's example_configs/<file> for an old or
    relative example_configs path that does not exist (moved_example_config)."""
    return moved_example_config(name) or name


def load_d12_config(filename: str, config_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Load D12 configuration from a JSON file.
    
    Args:
        filename: Configuration filename
        config_dir: Directory containing config (searches multiple locations)
        
    Returns:
        dict: Configuration dictionary
        
    Raises:
        FileNotFoundError: If configuration file not found
        ValueError: If configuration format is invalid
    """
    # Possible search paths
    search_paths = []
    
    # If absolute path, use it directly
    if os.path.isabs(filename):
        search_paths.append(filename)
    else:
        # Add config_dir if specified
        if config_dir:
            search_paths.append(os.path.join(config_dir, filename))
        
        # Add common search locations
        search_paths.extend([
            filename,  # Current directory
            os.path.join(os.getcwd(), 'd12_configs', filename),
            os.path.join(os.path.dirname(__file__), 'example_configs', filename),
            os.path.join(os.path.dirname(__file__), 'd12_configs', filename),
        ])
    # an old $MACE_HOME/Crystal_d12/example_configs/<file> path (the folder
    # moved into this package in 1.1.7), or a relative .../example_configs/<file>
    moved = moved_example_config(filename)
    if moved:
        search_paths.append(moved)

    # Try to find and load the file
    config_data = None
    loaded_from = None
    
    for path in search_paths:
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    config_data = json.load(f)
                loaded_from = path
                break
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path}: {e}")
    
    if config_data is None:
        raise FileNotFoundError(
            f"Configuration file '{filename}' not found. Searched locations:\n" + 
            "\n".join(f"  - {p}" for p in search_paths)
        )
    
    # Validate format
    if not isinstance(config_data, dict):
        raise ValueError(f"Invalid configuration format in {loaded_from}")
    
    # Check for version compatibility
    version = config_data.get("version", "0.0")
    if version not in ["1.0"]:
        print(f"Warning: Configuration version {version} may not be fully compatible")
    
    # Extract configuration (a bare file is the configuration itself)
    config = unwrap_d12_config(config_data)
    
    print(f"Loaded configuration from: {loaded_from}")
    return config


def unwrap_d12_config(data: Any) -> Any:
    """The settings inside a saved configuration file.

    ``save_d12_config`` and the files in ``example_configs/`` wrap the
    settings in ``{"version", "type": "d12_configuration", "configuration"}``.
    Every reader goes through here, so a wrapped file and a bare settings
    dict (what cif2d12 --save_options and the workflow planner write) load
    the same way. Anything that is not such an envelope is returned as is.
    """
    if (isinstance(data, dict) and isinstance(data.get("configuration"), dict)
            and (data.get("type") == "d12_configuration"
                 or set(data) <= {"version", "type", "configuration"})):
        return apply_external_basis_family(data["configuration"])
    return apply_external_basis_family(data)


# "external_basis_family" names a bundled external basis family in a
# configuration file instead of a path (which differs per checkout).
EXTERNAL_BASIS_FAMILIES = {
    "tz": "full.basis.triplezeta",
    "triplezeta": "full.basis.triplezeta",
    "dz": "full.basis.doublezeta",
    "doublezeta": "full.basis.doublezeta",
    "tz-rev2022": "full.basis.triplezeta.rev2022",
    "rev2022": "full.basis.triplezeta.rev2022",
}


def apply_external_basis_family(config: Any) -> Any:
    """Resolve ``"external_basis_family"`` to the bundled family's path.

    ``{"external_basis_family": "tz-rev2022"}`` sets basis_set_type EXTERNAL
    and basis_set / basis_set_path to that family's path in this checkout.
    A config without the key is returned unchanged (the same object); one
    with it is copied, never edited in place. An unknown name, or a
    basis_set_path naming a different directory, is a ValueError.
    """
    if not isinstance(config, dict) or "external_basis_family" not in config:
        return config
    name = str(config["external_basis_family"]).strip().lower()
    family = EXTERNAL_BASIS_FAMILIES.get(name)
    if family is None:
        raise ValueError(
            f"external_basis_family must be one of "
            f"{', '.join(sorted(EXTERNAL_BASIS_FAMILIES))} "
            f"(got {config['external_basis_family']!r})")
    from .basis_library import BASIS_SETS_DIR, bundled_family_for

    path = os.path.join(BASIS_SETS_DIR, family) + "/"
    given = config.get("basis_set_path")
    if given and bundled_family_for(given) != family:
        raise ValueError(
            f"external_basis_family {config['external_basis_family']!r} and "
            f"basis_set_path {given!r} name different basis sets")
    resolved = dict(config)
    resolved.update(basis_set_type="EXTERNAL", basis_set=path, basis_set_path=path)
    return resolved


# cif2d12 option name for each configuration-file field that is spelled
# differently (the configuration files use opt2d12's names)
_CONFIG_TO_CIF_KEYS = {
    "dispersion": "use_dispersion",
    "spin_polarized": "is_spin_polarized",
}
_SCF_TO_CIF_KEYS = {"method": "scf_method", "maxcycle": "scf_maxcycle",
                    "fmixing": "fmixing"}
_HF_METHODS = ("RHF", "UHF", "HF3C", "HFSOL3C")
_DIMENSIONALITIES = ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE")
_SYMMETRY_HANDLING = ("CIF", "SPGLIB", "P1")


def _basis_key(name: Any) -> str:
    """A basis-set name for comparison only: DEF2-MSVP, def2-mSVP and
    def2msvp are one basis. The name written to a deck is never this."""
    return re.sub(r"[^0-9A-Z]", "", str(name).upper())


def hf_without_method(spin: bool) -> Tuple[str, str]:
    """An options file that says "method": "HF" and names neither RHF nor UHF (one saved before 1.1.7):
    the Hartree-Fock method it reads and the note said where it is read. It follows spin polarization,
    UHF when spin is on and RHF when it is off (Marcus, 2026-11-12, "Q-HF b"; as plain Hartree-Fock
    defaults in every route, 2026-11-10, "H1 a"); 1.1.6 read RHF whatever the spin."""
    method = "UHF" if spin else "RHF"
    return method, (f"Note: the options file names HF without RHF or UHF: {method}, as spin polarization is "
                    f"{'on' if spin else 'off'} (1.1.6 read RHF); set hf_method to choose")


def config_to_cif_options(data: Any) -> Dict[str, Any]:
    """Options for ``NewCifToD12.py --batch`` from a loaded options file.

    Accepts both shapes an options file comes in:

    * the flat options dict cif2d12 itself saves (``dft_functional``,
      ``use_dispersion``, ``scf_method``, ...) - kept as written, a
      functional's letter case aside;
    * a configuration file (``example_configs/*.json``, ``save_d12_config``)
      - unwrapped, and its opt2d12-style names (``functional``,
      ``dispersion``, ``spin_polarized``, ``scf_settings``) mapped onto
      cif2d12's.

    A key the file already has in cif2d12's spelling always wins, and a
    basis set the file names is written exactly as spelled. Settings a
    configuration file leaves out get the interactive defaults: 3D
    ``CRYSTAL``, CIF symmetry written as the asymmetric unit, INTERNAL basis.
    A 3c method with no basis set gets the one it is defined on
    (``basis_requirements``); one paired with a different basis is written
    as asked, with a warning (CRYSTAL23 runs it - the lead perovskites need
    HSE-3c on POB-TZVP-REV2 because its internal def2-mSVP has no Pb - but
    the 3c corrections were fitted to the defining basis).
    ``calculation_type`` is read case-insensitively ("opt" is OPT).

    Raises:
        ValueError: the file cannot describe a deck (missing or unknown
        method/calculation type/functional/basis, bad dimensionality or
        symmetry setting).
    """
    config = unwrap_d12_config(data)
    if not isinstance(config, dict):
        raise ValueError("options file does not contain a settings object")
    config = {k: functional_spelling(v) if k in ("functional", "dft_functional", "hf_method") else v
              for k, v in config.items()}
    if isinstance(config.get("method_modifications"), dict):
        config["method_modifications"] = {k: functional_spelling(v) if k == "functional" else v
                                          for k, v in config["method_modifications"].items()}
    opts = dict(config)

    for src, dst in _CONFIG_TO_CIF_KEYS.items():
        if dst not in opts and src in config:
            opts[dst] = config[src]
    scf = config.get("scf_settings")
    if isinstance(scf, dict):
        for src, dst in _SCF_TO_CIF_KEYS.items():
            if dst not in opts and src in scf:
                opts[dst] = scf[src]

    calc_type = str(opts.get("calculation_type") or "").upper()
    if calc_type not in ("SP", "OPT", "FREQ"):
        raise ValueError(
            f"calculation_type must be SP, OPT or FREQ "
            f"(got {opts.get('calculation_type')!r})")
    opts["calculation_type"] = calc_type
    if calc_type == "OPT" and not opts.get("optimization_type"):
        opts["optimization_type"] = "FULLOPTG"

    method = str(opts.get("method") or "").upper()
    if method not in ("DFT", "HF"):
        raise ValueError(f"method must be DFT or HF (got {opts.get('method')!r})")
    opts["method"] = method

    if method == "DFT":
        if not opts.get("dft_functional"):
            opts["dft_functional"] = config.get("functional")
        if not opts.get("dft_functional"):
            raise ValueError("a DFT options file must name its functional "
                             "('functional' or 'dft_functional')")
        method_name = opts["dft_functional"]
        if method_name in _HF_METHODS:
            print(f"Note: {method_name} is a Hartree-Fock method: the deck is written with method HF")
            method = opts["method"] = "HF"
            opts["hf_method"] = opts.pop("dft_functional")
    if method == "HF":
        if not opts.get("hf_method") and not config.get("functional"):
            opts["hf_method"], note = hf_without_method(bool(opts.get("is_spin_polarized")))
            print(note)
        if not opts.get("hf_method"):
            opts["hf_method"] = str(config.get("functional")).upper()
        if opts["hf_method"] not in _HF_METHODS:
            raise ValueError(f"HF method must be one of {', '.join(_HF_METHODS)} "
                             f"(got {opts['hf_method']!r})")
        method_name = opts["hf_method"]

    # no dimensionality: each CIF's own, detected when its deck is written (mace convert)
    if "dimensionality" in opts and opts["dimensionality"] not in _DIMENSIONALITIES:
        raise ValueError(f"dimensionality must be one of "
                         f"{', '.join(_DIMENSIONALITIES)} "
                         f"(got {opts['dimensionality']!r})")
    # The interactive defaults (configure_symmetry_handling): the CIF's own
    # space group, written as its asymmetric unit
    opts.setdefault("symmetry_handling", "CIF")
    opts.setdefault("write_only_unique", True)
    if opts["symmetry_handling"] not in _SYMMETRY_HANDLING:
        raise ValueError(f"symmetry_handling must be one of "
                         f"{', '.join(_SYMMETRY_HANDLING)} "
                         f"(got {opts['symmetry_handling']!r})")

    required = required_basis_for(method_name)
    if required:
        given = opts.get("basis_set")
        if not given:
            opts["basis_set"] = required
            opts["basis_set_type"] = "INTERNAL"
        elif _basis_key(given) != _basis_key(required):
            print(f"Warning: {method_name} is defined on the {required} basis "
                  f"set; the options file names {given!r}, which is used as "
                  f"written (the 3c corrections were fitted to {required}).",
                  file=sys.stderr)
    # A workflow step can swap the functional through method_modifications,
    # which cif2d12 applies after this point; warn about its basis too, but
    # leave the deck as asked.
    override = (opts.get("method_modifications") or {}).get("functional")
    override_required = required_basis_for(override) if override else None
    given = opts.get("basis_set")
    if (override_required and given
            and _basis_key(given) != _basis_key(override_required)):
        print(f"Warning: {override} is defined on the {override_required} basis "
              f"set; the options file names {given!r}, which is used as "
              f"written (the 3c corrections were fitted to {override_required}).",
              file=sys.stderr)
    if not opts.get("basis_set"):
        raise ValueError("the options file names no basis_set")
    opts.setdefault("basis_set_type", "INTERNAL")

    charge_issues = charge_option_issues(opts)
    if charge_issues:
        raise ValueError("; ".join(charge_issues))

    opts.setdefault("is_spin_polarized", False)
    opts.setdefault("use_dispersion", False)
    if not isinstance(opts.get("tolerances"), dict):
        opts["tolerances"] = scf_tolerances("1")
    opts.setdefault("scf_method", "DIIS")
    return opts


def charge_option_issues(config: Dict[str, Any]) -> List[str]:
    """Type problems in the charged-system keys of a config (ion_charges.py)."""
    issues = []
    if config.get("ion_charges") not in (None, "auto", "none"):
        issues.append("ion_charges must be 'auto'")
    q = config.get("net_charge")
    if q is not None and (isinstance(q, bool) or not isinstance(q, (int, float))):
        issues.append("net_charge must be a number")
    states = config.get("site_states")
    if states is not None:
        if not isinstance(states, list) or not all(
                isinstance(s, dict) and isinstance(s.get("atom"), int)
                and isinstance(s.get("shell_charges"), list)
                and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in s["shell_charges"])
                for s in states):
            issues.append('site_states must be a list of {"atom": <1-based int>, '
                          '"shell_charges": [numbers]}')
        if q is None:
            issues.append("site_states needs net_charge")
    scale = config.get("fragment_bond_scale")
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))
                              or scale <= 0):
        issues.append("fragment_bond_scale must be a positive number")
    if config.get("chemod") not in (None, "auto", "yes", "no"):
        issues.append("chemod must be auto, yes or no")
    return issues


def validate_d12_config(config: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate D12 configuration for completeness and compatibility.
    
    Args:
        config: Configuration dictionary to validate
        
    Returns:
        tuple: (is_valid, list_of_issues)
    """
    issues = []
    
    # Required fields for all calculations
    required_base = ["calculation_type", "method"]
    
    # Check base requirements
    for field in required_base:
        if field not in config:
            issues.append(f"Missing required field: {field}")
    
    if not issues:  # Only continue if base fields exist
        calc_type = config["calculation_type"]
        method = config["method"]
        
        # Method-specific requirements
        if method == "DFT":
            if "functional" not in config:
                issues.append("DFT method requires 'functional' field")
            if "dft_grid" not in config and not config.get("is_3c_method", False):
                issues.append("DFT method requires 'dft_grid' field (unless 3C method)")
        
        # Calculation type specific requirements
        if calc_type == "OPT":
            if "optimization_type" not in config:
                issues.append("OPT calculation requires 'optimization_type' field")
            if "optimization_settings" not in config:
                issues.append("OPT calculation requires 'optimization_settings' field")
                
        elif calc_type == "FREQ":
            if "freq_settings" not in config:
                issues.append("FREQ calculation requires 'freq_settings' field")
        
        # Basis set requirements
        if "basis_set" not in config:
            issues.append("Missing required field: basis_set")
        if "basis_set_type" not in config:
            issues.append("Missing required field: basis_set_type")
        
        issues.extend(charge_option_issues(config))

        # Tolerance requirements
        if "tolerances" not in config:
            issues.append("Missing required field: tolerances")
        elif isinstance(config["tolerances"], dict):
            if "TOLINTEG" not in config["tolerances"]:
                issues.append("tolerances must include TOLINTEG")
            if "TOLDEE" not in config["tolerances"]:
                issues.append("tolerances must include TOLDEE")
    
    is_valid = len(issues) == 0
    return is_valid, issues


def list_available_configs(config_dir: Optional[str] = None) -> List[Dict[str, str]]:
    """
    List all available configuration files.
    
    Args:
        config_dir: Directory to search (default: searches multiple locations)
        
    Returns:
        list: List of dictionaries with 'name', 'path', and 'description'
    """
    configs = []
    
    # Search locations
    search_dirs = []
    if config_dir:
        search_dirs.append(config_dir)
    else:
        search_dirs.extend([
            os.path.join(os.getcwd(), 'd12_configs'),
            os.path.join(os.path.dirname(__file__), 'example_configs'),
            os.path.join(os.path.dirname(__file__), 'd12_configs'),
        ])
    
    # Search for JSON files
    for dir_path in search_dirs:
        if os.path.exists(dir_path):
            for filename in os.listdir(dir_path):
                if filename.endswith('.json'):
                    filepath = os.path.join(dir_path, filename)
                    try:
                        config = load_d12_config(filepath)
                        configs.append({
                            'name': filename,
                            'path': filepath,
                            'description': config.get('description', 'No description'),
                            'calc_type': config.get('calculation_type', 'Unknown')
                        })
                    except:
                        # Skip invalid files
                        pass
    
    # Add built-in templates
    for name, config in get_default_d12_configs().items():
        configs.append({
            'name': f"{name} (built-in)",
            'path': "built-in",
            'description': config.get('description', 'No description'),
            'calc_type': config.get('calculation_type', 'Unknown')
        })
    
    return configs


def get_default_d12_config(template_name: str) -> Dict[str, Any]:
    """
    Get a default configuration template by name.
    
    Args:
        template_name: Name of the template
        
    Returns:
        dict: Configuration dictionary
        
    Raises:
        ValueError: If template not found
    """
    templates = get_default_d12_configs()
    
    if template_name in templates:
        return templates[template_name].copy()
    else:
        available = list(templates.keys())
        raise ValueError(
            f"Template '{template_name}' not found. Available templates:\n" +
            "\n".join(f"  - {t}" for t in available)
        )


def apply_config_to_options(config: Dict[str, Any], options: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply configuration settings to an options dictionary.
    
    This maps configuration fields to the format expected by d12 creation scripts.
    
    Args:
        config: Configuration dictionary from JSON
        options: Options dictionary to update
        
    Returns:
        dict: Updated options dictionary
    """
    # Direct mappings
    direct_mappings = [
        'calculation_type', 'method', 'functional', 'dispersion',
        'basis_set', 'basis_set_type', 'basis_set_path',
        'dft_grid', 'spin_polarized', 'spinlock', 'spinlock_cycles',
        'use_smearing', 'smearing_width', 'dimensionality',
        'symmetry_handling', 'write_only_unique', 'validate_symmetry',
        'trigonal_axes', 'origin_setting', 'nonstandard_setting', 'cif_setting', 'is_3c_method',
        # charged systems (ion_charges.py): opt-in
        'ion_charges', 'net_charge', 'site_states', 'fragment_bond_scale', 'chemod'
    ]
    
    for field in direct_mappings:
        if field in config:
            options[field] = config[field]
    
    # Handle nested configurations
    if 'tolerances' in config:
        options['tolerances'] = config['tolerances'].copy()
    
    if 'optimization_settings' in config and config.get('calculation_type') == 'OPT':
        options['optimization_type'] = config.get('optimization_type', 'FULLOPTG')
        for key, value in config['optimization_settings'].items():
            options[f'opt_{key}'] = value
    
    if 'scf_settings' in config:
        for key, value in config['scf_settings'].items():
            options[f'scf_{key}'] = value
    
    if 'freq_settings' in config and config.get('calculation_type') == 'FREQ':
        options['freq_settings'] = config['freq_settings'].copy()
    
    # Handle k-points if specified
    if 'k_points' in config:
        options['k_points'] = config['k_points']
    
    return options


def print_config_summary(config: Dict[str, Any]) -> None:
    """
    Print a human-readable summary of a configuration.
    
    Args:
        config: Configuration dictionary
    """
    print("\n" + "="*60)
    print("D12 Configuration Summary")
    print("="*60)
    
    # Basic info
    print(f"Name: {config.get('name', 'Unnamed')}")
    print(f"Description: {config.get('description', 'No description')}")
    print(f"Calculation Type: {config.get('calculation_type', 'Unknown')}")
    
    # Method and theory
    print(f"\nMethod: {config.get('method', 'Unknown')}")
    if config.get('method') == 'DFT':
        print(f"Functional: {config.get('functional', 'Unknown')}")
        print(f"Dispersion: {'Yes' if config.get('dispersion') else 'No'}")
        print(f"DFT Grid: {config.get('dft_grid', 'Default')}")
    
    # Basis set
    print(f"\nBasis Set: {config.get('basis_set', 'Unknown')}")
    print(f"Basis Set Type: {config.get('basis_set_type', 'Unknown')}")
    
    # Convergence
    if 'tolerances' in config:
        print(f"\nTolerances:")
        print(f"  TOLINTEG: {config['tolerances'].get('TOLINTEG', 'Default')}")
        print(f"  TOLDEE: {config['tolerances'].get('TOLDEE', 'Default')}")
    
    # Calculation specific
    if config.get('calculation_type') == 'OPT' and 'optimization_settings' in config:
        print(f"\nOptimization Settings:")
        opt = config['optimization_settings']
        print(f"  Convergence: TOLDEG={opt.get('toldeg', 'Default')} TOLDEX={opt.get('toldex', 'Default')}")
        print(f"  Max Cycles: {opt.get('maxcycle', 'Default')}")
    
    print("="*60 + "\n")
