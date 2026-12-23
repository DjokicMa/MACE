#!/usr/bin/env python3
"""
Interactive configuration functions for D12 file creation.
Consolidates user interaction and configuration from NewCifToD12.py and CRYSTALOptToD12.py.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""

import os
import sys
from typing import Callable, Dict, List, Optional, Any, Tuple
import json

# Import necessary constants and utilities
from .d12_constants import (
    DEFAULT_SETTINGS, DEFAULT_OPT_SETTINGS, DEFAULT_TOLERANCES,
    FUNCTIONAL_CATEGORIES, CATEGORY_DEFAULT, COMMON_FUNCTIONALS, DFT_GRID_OPTIONS,
    DISPERSION_OPTIONS, SMEARING_OPTIONS, DEFAULT_FREQ_SETTINGS,
    SPACEGROUP_SYMBOLS, PRINT_OPTIONS, D3_FUNCTIONALS, yes_no_prompt, get_valid_input,
    configure_tolerances, configure_scf_settings, select_basis_set,
    configure_dft_grid, configure_dispersion, configure_spin_polarization,
    configure_smearing, safe_float, safe_int,
    crystal23_functional_keyword, mace_functional_name,
    UNRECOGNISED_FUNCTIONAL_FALLBACK,
    CUSTOM_FUNCTIONAL, describe_custom_functional,
    SCF_TOLERANCE_PRESETS, scf_tolerances, describe_scf_preset,
    FREQ_SCF_LEVEL, freq_default_tolerances, INTERNAL_BASIS_SETS,
    KEEP_PARENT_OPTION, FREQ_TIGHTER_OPTION, describe_scf_values, scf_preset_for,
    default_grid_for, is_meta_gga, describe_opt_type, scf_levels, followup_grid,
    freq_loose_rejected, freq_answers_ended, grid_warning, _stdin_is_terminal,
)

# Import calculation-specific modules
from .d12_calc_basic import configure_single_point, configure_optimization, write_optimization_section
from .d12_calc_freq import (
    get_frequency_configuration, get_advanced_frequency_settings,
    write_frequency_section, write_anharm_section
)


def display_default_settings(scratch: Optional[Dict[str, Any]] = None, detected: Optional[List[str]] = None,
                             given: Optional[str] = None):
    """Display default calculation settings (with a project folder's
    functional and basis set, ``scratch_defaults()``, when it sets them);
    the dimensionality line as ``dimensionality_line(detected, given)`` says it"""
    scratch = scratch or {}
    print("\n" + "="*60)
    print("DEFAULT RECOMMENDED SETTINGS FOR CRYSTAL23")
    print("="*60)
    
    print("\n### SYMMETRY SETTINGS ###")
    print(f"Symmetry handling: CIF (Use symmetry as defined in the CIF file)")
    print(f"Trigonal axes: AUTO (Use setting as detected in CIF)")
    print(f"High symmetry space groups: AUTO (Use origin as detected in CIF)")
    print(f"Atom writing: Unique atoms only (use symmetry operations)")
    
    print("\n### CALCULATION SETTINGS ###")
    print(f"Dimensionality: {dimensionality_line(detected, given)}")
    print(f"Calculation type: OPT (Geometry optimization)")
    print(f"Optimization type: {describe_opt_type('FULLOPTG')}")
    print(f"Optimization parameters:")
    print(f"  - TOLDEG: {DEFAULT_OPT_SETTINGS['toldeg']} (RMS of gradient)")
    print(f"  - TOLDEX: {DEFAULT_OPT_SETTINGS['toldex']} (RMS of displacement)")
    print(f"  - TOLDEE: {DEFAULT_OPT_SETTINGS['toldee']} (Energy convergence)")
    print(f"  - MAXCYCLE: 800 (Max optimization steps)")
    print(f"  - MAXTRADIUS: Not set (default)")
    
    print("\n### BASIS SET AND DFT SETTINGS ###")
    print(f"Method: {DEFAULT_SETTINGS['method_type']}")
    print(f"Basis set type: {DEFAULT_SETTINGS['basis_set_type']}")
    if "basis_set" in scratch:
        print(f"Basis set: {scratch['basis_set'][0]} (from {scratch['basis_set'][1]})")
    else:
        print(f"Basis set: {DEFAULT_SETTINGS['basis_set']} (Triple-ζ + polarization, revised)")
    if "functional" in scratch:
        base, d3, src = scratch["functional"]
        d3 = (base in D3_FUNCTIONALS) if d3 is None else d3
        print(f"DFT functional: {base}{'-D3' if d3 else ''} (from {src})")
    else:
        print(f"DFT functional: {DEFAULT_SETTINGS['functional']}-D3 (Screened hybrid with D3 dispersion)")
    if "functional" in scratch and is_meta_gga(scratch["functional"][0]):
        # a meta-GGA deck writes no grid keyword: CRYSTAL23 uses its own larger grid
        print("DFT grid: DEFAULT (CRYSTAL23's own grid for a meta-GGA: XXXLGRID; HUGEGRID for SCAN-based)")
    else:
        print(f"DFT grid: {DEFAULT_SETTINGS['dft_grid']} (Extra large grid, most accurate)")
    print(f"Spin polarized: {'Yes' if DEFAULT_SETTINGS['spin_polarized'] else 'No'}")
    print(f"Fermi smearing: No")
    
    print("\n### SCF SETTINGS ###")
    print(f"Tolerances: TOLINTEG={DEFAULT_TOLERANCES['TOLINTEG']}, TOLDEE={DEFAULT_TOLERANCES['TOLDEE']}")
    print(f"SCF method: DIIS")
    print(f"SCF max cycles: 800")
    print(f"FMIXING: {DEFAULT_SETTINGS.get('fmixing', 30)}%")


def display_current_settings(settings: Dict[str, Any], extracted: bool = False, expert_mode: bool = False):
    """Display current calculation settings from parsed files
    
    Args:
        settings: Dictionary of settings to display
        extracted: If True, shows as "EXTRACTED CALCULATION SETTINGS"
        expert_mode: If True, shows all available settings in detail
    """
    print("\n" + "="*60)
    if extracted:
        if expert_mode:
            print("EXTRACTED CALCULATION SETTINGS (EXPERT MODE)")
        else:
            print("EXTRACTED CALCULATION SETTINGS")
    else:
        print("CURRENT CALCULATION SETTINGS")
    print("="*60)
    
    # Structure information (only for extracted settings)
    if extracted:
        print(f"\n### STRUCTURE INFORMATION ###")
        dimensionality = settings.get('dimensionality', 'CRYSTAL')
        print(f"Dimensionality: {DIMENSIONALITY_SHOWN.get(dimensionality, dimensionality)}")
        print(f"Space group: {settings.get('spacegroup', 'N/A')}")
        print(f"Origin setting: {settings.get('origin_setting', '0 0 0')}")
        if settings.get("conventional_cell"):
            cell = settings["conventional_cell"]
            # Ensure all cell parameters are floats
            try:
                a, b, c = float(cell[0]), float(cell[1]), float(cell[2])
                alpha, beta, gamma = float(cell[3]), float(cell[4]), float(cell[5])
                print(f"Unit cell: a={a:.4f}, b={b:.4f}, c={c:.4f}")
                print(f"           α={alpha:.2f}°, β={beta:.2f}°, γ={gamma:.2f}°")
            except (TypeError, ValueError, IndexError) as e:
                # If conversion fails, just print the raw values
                print(f"Unit cell: {cell}")
    
    # Method settings
    print(f"\n### METHOD AND BASIS SET ###")
    if not settings.get("functional") and settings.get("unrecognised_functional"):
        print(f"Method: DFT")
        print(f"Functional: {settings['unrecognised_functional']} (not recognized)")
    elif settings.get("functional"):
        func = settings["functional"]
        # Determine if this is a Hartree-Fock method or DFT
        if func in ["RHF", "UHF", "HF3C", "HFSOL3C"]:
            print(f"Method: Hartree-Fock ({func})")
            if settings.get("is_3c_method"):
                print(f"  (3c composite method)")
        else:
            # It's a DFT functional
            if settings.get("dispersion") and "-D3" not in func:
                func += "-D3"
            print(f"Method: DFT")
            print(f"Functional: {func}")
            if settings.get("is_3c_method"):
                print(f"  (3c composite method)")
    else:
        print(f"Method: Hartree-Fock (RHF)")
    
    basis_info = f"Basis set: {settings.get('basis_set', 'N/A')} ({settings.get('basis_set_type', 'INTERNAL')})"
    if settings.get("has_original_external_basis"):
        basis_info += " [D12 data available]"
    print(basis_info)
    
    if settings.get("dft_grid"):
        print(f"DFT grid: {settings.get('dft_grid')}")
    elif settings.get("functional") and settings["functional"] not in ["HF", "RHF", "UHF"]:
        print(f"DFT grid: DEFAULT")
    
    # Electronic structure settings
    print(f"\n### ELECTRONIC STRUCTURE ###")
    print(f"Spin polarized: {'Yes' if settings.get('spin_polarized') else 'No'}")
    if settings.get('spin_polarized') and expert_mode:
        print(f"SPINLOCK: {settings.get('spinlock', 0)}")
    
    if settings.get("smearing"):
        print(f"Fermi smearing: Yes (width={settings.get('smearing_width', 0.01)})")
    else:
        print(f"Fermi smearing: No")
    
    # Tolerances
    print(f"\n### CONVERGENCE CRITERIA ###")
    if settings.get("tolerances"):
        tolinteg = settings['tolerances'].get('TOLINTEG')
        toldee = settings['tolerances'].get('TOLDEE')
        
        # Handle TOLINTEG as either string or list
        if isinstance(tolinteg, list):
            tolinteg_str = ' '.join(map(str, tolinteg))
        else:
            tolinteg_str = str(tolinteg) if tolinteg else 'N/A'
            
        print(f"TOLINTEG: {tolinteg_str}")
        print(f"TOLDEE: {toldee if toldee else 'N/A'}")
    
    # SCF settings
    if settings.get("scf_settings"):
        scf = settings["scf_settings"]
        print(f"\n### SCF SETTINGS ###")
        print(f"SCF method: {scf.get('method', 'DIIS')}")
        print(f"SCF max cycles: {scf.get('maxcycle', 800)}")
        fmixing_val = scf.get('fmixing', 30)
        # Ensure fmixing is a number
        try:
            fmixing_val = int(fmixing_val)
        except (TypeError, ValueError):
            fmixing_val = 30  # Default
        print(f"FMIXING: {fmixing_val}%")
        
        if expert_mode:
            if scf.get('histdiis'):
                print(f"HISTDIIS: {scf['histdiis']}")
            if scf.get('ppan'):
                print(f"PPAN: Yes (Mulliken population analysis)")
            if scf.get('biposize'):
                print(f"BIPOSIZE: {scf['biposize']}")
            if scf.get('exchsize'):
                print(f"EXCHSIZE: {scf['exchsize']}")
            if scf.get('broyden_w0'):
                print(f"BROYDEN W0: {scf['broyden_w0']}")
    
    # K-points
    if settings.get("k_points"):
        print(f"\n### K-POINTS ###")
        k_points = settings['k_points']
        if isinstance(k_points, str):
            print(f"K-points: {k_points}")
        else:
            print(f"K-points: {k_points}")
    
    # Calculation-specific settings (expert mode)
    if expert_mode:
        # Optimization settings
        if settings.get("optimization_settings"):
            opt = settings["optimization_settings"]
            print(f"\n### OPTIMIZATION SETTINGS ###")
            print(f"Optimization type: {describe_opt_type(opt.get('type', settings.get('optimization_type', 'FULLOPTG')))}")
            if opt.get('toldeg') is not None:
                print(f"TOLDEG: {opt['toldeg']} (RMS gradient)")
            if opt.get('toldex') is not None:
                print(f"TOLDEX: {opt['toldex']} (RMS displacement)")
            if opt.get('toldee') is not None:
                print(f"TOLDEE: {opt['toldee']} (energy convergence)")
            if opt.get('maxcycle') is not None:
                print(f"MAXCYCLE: {opt['maxcycle']}")
            if opt.get('maxtradius') is not None:
                print(f"MAXTRADIUS: {opt['maxtradius']}")
            if opt.get('convergence'):
                print(f"Convergence preset: {opt['convergence']}")
        
        # Frequency settings
        if settings.get("freq_settings"):
            freq = settings["freq_settings"]
            print(f"\n### FREQUENCY SETTINGS ###")
            freq_mode = freq.get('freq_mode', 'FREQCALC')
            print(f"Frequency mode: {freq_mode}")
            
            if freq_mode == 'ANHARM':
                if freq.get('h_atom'):
                    print(f"H atom label: {freq['h_atom']}")
                if freq.get('keep_symmetry') is not None:
                    print(f"Keep symmetry: {freq['keep_symmetry']}")
                if freq.get('points26'):
                    print(f"Points: 26")
                else:
                    print(f"Points: 7")
                if freq.get('isotopes'):
                    print(f"Isotopes: {freq['isotopes']}")
            else:
                # FREQCALC mode
                if freq.get('template'):
                    print(f"Template: {freq['template']}")
                if freq.get('dispersion'):
                    print(f"Dispersion calculation: Yes")
                if freq.get('ir_raman'):
                    print(f"IR/Raman intensities: Yes")
                if freq.get('modes'):
                    print(f"Selected modes: {freq['modes']}")
                if freq.get('temprange'):
                    temps = freq['temprange']
                    if isinstance(temps, tuple) and len(temps) == 3:
                        print(f"Temperature range: {temps[1]}-{temps[2]}K ({temps[0]} points)")
                if freq.get('pressrange'):
                    press = freq['pressrange']
                    if isinstance(press, tuple) and len(press) == 3:
                        print(f"Pressure range: {press[1]}-{press[2]} MPa ({press[0]} points)")
                
                # Phonon bands
                if freq.get('bands'):
                    bands = freq['bands']
                    print(f"\nPhonon band structure:")
                    print(f"  SHRINK: {bands.get('shrink', 16)}")
                    print(f"  Points per segment: {bands.get('npoints', 100)}")
                    if bands.get('path') == 'AUTO':
                        print(f"  Path: AUTO (from space group)")
                    elif bands.get('path'):
                        print(f"  Path: {bands['path']}")
                
                # Phonon DOS
                if freq.get('pdos'):
                    pdos = freq['pdos']
                    print(f"\nPhonon DOS:")
                    print(f"  Max frequency: {pdos.get('max_freq', 2000)} cm⁻¹")
                    print(f"  Number of bins: {pdos.get('nbins', 200)}")
                    print(f"  Projected: {'Yes' if pdos.get('projected', True) else 'No'}")
        
        # Additional settings
        if settings.get('levshift'):
            print(f"\n### LEVEL SHIFTING ###")
            print(f"LEVSHIFT: {settings['levshift'].get('shift', 5.0)} Hartree")
            print(f"Cycles: {settings['levshift'].get('ncycles', 30)}")
        
        if settings.get('print_options'):
            print(f"\n### PRINT OPTIONS ###")
            print(f"Options: {', '.join(settings['print_options'])}")
        
        if settings.get('ghost_atoms'):
            print(f"\n### GHOST ATOMS ###")
            print(f"Type: {settings['ghost_atoms'].get('type')}")
            if settings['ghost_atoms'].get('distance'):
                print(f"Distance: {settings['ghost_atoms']['distance']} Å")
            if settings['ghost_atoms'].get('positions'):
                print(f"Positions: {settings['ghost_atoms']['positions']}")
            if settings['ghost_atoms'].get('atom_numbers'):
                print(f"Atom numbers: {settings['ghost_atoms']['atom_numbers']}")
        
        # the optimization's EXTPRESS (optimization_settings), or the old top-level key
        pressure = settings.get('external_pressure') or (settings.get('optimization_settings') or {}).get('external_pressure')
        if pressure:
            print(f"\n### TARGET PRESSURE ###")
            print(f"Target pressure: {pressure.get('pressure', 0.0)} GPa")
    
    print("="*60)


# Opt-in back-navigation primitive (no-op input() if menu_nav is unavailable).
try:
    from .menu_nav import nav_read as _nav_read, note_refused as _note_refused
except Exception:  # pragma: no cover - defensive fallback
    def _nav_read(prompt="", valid_set=None):
        return input(prompt)

    def _note_refused(question=""):
        pass


# Typed answers a menu also takes besides its numbers: {prompt: text -> the menu's key or None}. A menu
# sets one for the length of its prompt (configure_method: a functional's name at the method or family
# prompt). A number is always read as a number; only text that is not a key reaches an alias.
_CHOICE_ALIASES: Dict[str, Any] = {}


def get_user_choice(prompt: str, options: List[Tuple[str, str]], default: str = "1",
                    piped_old: Optional[Dict[str, Any]] = None) -> str:
    """Get user choice from a list of options with concise prompting
    
    Args:
        prompt: Base prompt like "Select calculation type"
        options: List of (key, description) tuples
        default: Default choice key
        piped_old: answers an older MACE's scripts gave at this question's place, each with what it means: with
            no terminal, a first answer among them is returned as that meaning instead of a key
        
    Returns:
        Selected key
    """
    # Don't print the prompt here as it's already printed in the calling code
    valid_keys = [opt[0] for opt in options]
    alias = _CHOICE_ALIASES.get(prompt)
    # Use _nav_read on the FIRST read too (not plain input): otherwise a single 'b'
    # back-request is only intercepted on the retry, so the user must press 'b'
    # twice. _nav_read is a pass-through when no back-nav flow is active.
    choice = _nav_read(f"{prompt} (default: {default}): ", valid_set=valid_keys).strip() or default
    if piped_old and choice.lower() in piped_old and not _stdin_is_terminal():
        return piped_old[choice.lower()]
    if alias and choice not in valid_keys:
        choice = alias(choice) or choice

    invalid = 0
    while choice not in valid_keys:
        invalid += 1
        from .d12_constants import stop_if_out_of_step
        stop_if_out_of_step(invalid, prompt, f"one of {', '.join(valid_keys)}")
        print(f"Invalid input. Please choose from: {', '.join(valid_keys)}")
        choice = _nav_read(f"{prompt} (default: {default}): ", valid_set=valid_keys).strip() or default
        if alias and choice not in valid_keys:
            choice = alias(choice) or choice
    
    return choice


#: set by CRYSTALOptToD12 for the file in hand: called with the type chosen in
#: the menu, it raises ParentRefused when that parent cannot seed a 4-8 deck
FOLLOW_UP_CHECK = None

#: mace opt2d12's first question in MACE 1.1.6 was "Use these exact settings?": a y or n piped at the type question
#: that now comes first means the parent's settings and type (KEEP_116) or changed settings, the type next (MODIFY_116)
KEEP_116 = "keep the parent's settings (1.1.6)"
MODIFY_116 = "change the settings (1.1.6)"
OLD_FIRST_ANSWERS = {"y": KEEP_116, "yes": KEEP_116, "n": MODIFY_116, "no": MODIFY_116}


def _say_old_first(meaning, parent_type):
    """The one line saying how a 1.1.6 script's first answer was read (wrapped on a terminal, as the converters'
    other notes)."""
    from mace.utils import ui
    if meaning is KEEP_116:
        ui.print(f'\nNote: "y" is read as MACE 1.1.6 read its first question ("Use these exact settings?"): '
                 f"the parent's settings and calculation type ({parent_type or 'its own'}).")
    else:
        ui.print('\nNote: "n" is read as MACE 1.1.6 read its first question ("Use these exact settings?"): '
                 'the settings are changed; the calculation type is asked next.')


def get_calculation_type(from_parent: bool = False, piped_old: Optional[Dict[str, Any]] = None) -> str:
    """Get the type of calculation from user. ``from_parent`` (mace opt2d12, a
    finished run as the parent): the response-property modules and phonopy's
    displaced supercells too, appended after FREQ so the numbers 1-3 keep their
    meaning (as --calc-type offers them). ``piped_old``: get_user_choice's (its
    meaning is returned as it is)."""
    calc_options = [
        ("1", "Single Point (SP)"),
        ("2", "Optimization (OPT)"),
        ("3", "Frequency (FREQ)")
    ]
    
    calc_types = {
        "1": "SP",
        "2": "OPT",
        "3": "FREQ"
    }
    if from_parent:
        calc_options += [
            ("4", "Elastic, piezoelectric or photoelastic constants (ELASTIC)"),
            ("5", "Equation of state (EOS)"),
            ("6", "Quasi-harmonic approximation (QHA)"),
            ("7", "Dielectric response, CPHF/KS (CPHF)"),
            ("8", "Finite-displacement phonons with phonopy (PHONOPY)"),
        ]
        calc_types.update({"4": "ELASTIC", "5": "EOS", "6": "QHA", "7": "CPHF", "8": "PHONOPY"})

    print("\nSelect calculation type:")
    for key, desc in calc_options:
        print(f"{key}. {desc}")

    choice = get_user_choice("Select calculation type", calc_options, "2", piped_old=piped_old)
    if choice not in calc_types:
        return choice
    if from_parent and FOLLOW_UP_CHECK is not None:
        FOLLOW_UP_CHECK(calc_types[choice])
    return calc_types[choice]


def _required_basis_for(functional: Optional[str]) -> Optional[str]:
    """The basis a functional mandates (the 3c methods), else None."""
    if not functional:
        return None
    for info in FUNCTIONAL_CATEGORIES.values():
        reqs = info.get("basis_requirements") or {}
        if functional in info.get("functionals", []) and functional in reqs:
            return reqs[functional]
    return None


def select_basis_set_with_defaults(elements: List[int], method: str = "DFT",
                                 functional: Optional[str] = None,
                                 shared_mode: bool = False,
                                 current_basis_type: str = "INTERNAL",
                                 current_basis: str = "Not set") -> Dict[str, Any]:
    """
    Wrapper for select_basis_set that preserves current settings as defaults.

    This function temporarily patches the get_user_input function to use
    appropriate defaults based on current settings.
    """
    from . import d12_constants

    # Ensure current_basis is a string (handle None case)
    if current_basis is None:
        current_basis = "Not set"

    # Store the original get_user_input function
    original_get_user_input = d12_constants.get_user_input

    # Create a patched version that uses our defaults
    def patched_get_user_input(prompt, options, default, **kw):
        # the caller's keywords (listed=True: its menu is already printed) pass through
        # For basis type selection - use current setting as default but still prompt
        if "Select basis set type" in prompt:
            if current_basis_type == "EXTERNAL":
                return original_get_user_input(prompt, options, "1", **kw)
            else:
                return original_get_user_input(prompt, options, "2", **kw)

        # For external basis selection - use current setting as default but still prompt
        elif "Select external basis set" in prompt and current_basis_type == "EXTERNAL":
            if "triplezeta.rev2022" in current_basis:
                # The opt-in 2022 update: keep the parent's choice (option 4)
                return original_get_user_input(prompt, options, "4", **kw)
            elif "DZVP" in current_basis or "doublezeta" in current_basis:
                return original_get_user_input(prompt, options, "1", **kw)
            elif "TZVP" in current_basis or "triplezeta" in current_basis:
                return original_get_user_input(prompt, options, "2", **kw)
            else:
                return original_get_user_input(prompt, options, default, **kw)

        # For internal basis selection - use current setting as default but still prompt
        # The internal menu is filtered and numbered per element set, so pick
        # the entry whose name is the parent's basis rather than a fixed number.
        elif "select internal basis set" in prompt.lower() and current_basis_type == "INTERNAL":
            if isinstance(options, dict):
                for num, name in options.items():
                    if str(name).upper() == current_basis.upper():
                        return original_get_user_input(prompt, options, num, **kw)
            return original_get_user_input(prompt, options, default, **kw)

        elif "Enter your choice" in prompt and current_basis_type == "INTERNAL":
            # Map current basis to selection number
            basis_map = {
                "STO-3G": "1", "STO-6G": "2", "POB-DZVP": "3", "POB-DZVPP": "4",
                "POB-TZVP": "5", "POB-DZVP-REV2": "6", "POB-TZVP-REV2": "7",
                "MINIS": "8", "6-31G*": "9", "def2-SV(P)": "10", "def2-SVP": "11",
                "def-TZVP": "12", "def2-TZVP": "13"
            }

            # Try exact match first
            if current_basis in basis_map:
                return original_get_user_input(prompt, options, basis_map[current_basis], **kw)

            # Try partial matches for special cases
            for basis_name, choice in basis_map.items():
                if basis_name in current_basis or current_basis in basis_name:
                    return original_get_user_input(prompt, options, choice, **kw)

            # Default to TZVP-REV2 if not found
            return original_get_user_input(prompt, options, "7", **kw)

        # For all other prompts, use the original function
        return original_get_user_input(prompt, options, default, **kw)
    
    # Temporarily replace the function
    d12_constants.get_user_input = patched_get_user_input
    
    try:
        # Call the original select_basis_set with our patched input function
        result = select_basis_set(elements, method, functional, shared_mode)
    finally:
        # Always restore the original function
        d12_constants.get_user_input = original_get_user_input
    
    return result


def configure_dft_grid_with_defaults(functional: str, current_grid: str = "XLGRID", 
                                   shared_mode: bool = False,
                                   parent_functional: Optional[str] = None) -> Optional[str]:
    """
    Wrapper for configure_dft_grid that uses current grid as default.

    parent_functional is the parent deck's functional. For HSEsol-3c the grid
    is asked (configure_dft_grid warns for one coarser than XLGRID): the
    parent's grid is the default when the parent already ran HSEsol-3c, and
    XLGRID on a switch to it, as on opt2d12's config path.
    """
    from . import d12_constants
    
    # The other 3C methods set their own grid, so there is nothing to ask;
    # keep any grid the parent deck wrote (it used to be dropped here).
    if functional != "HSESOL3C" and ("-3C" in functional or functional.endswith("3C")):
        return current_grid if current_grid and current_grid != "DEFAULT" else None
    
    # Map grid names to choice numbers
    grid_map = {
        "OLDGRID": "1",
        "DEFAULT": "2", 
        "LGRID": "3",
        "XLGRID": "4",
        "XXLGRID": "5",
        "XXXLGRID": "6",
        "HUGEGRID": "7"
    }
    
    # Get the default choice based on current grid; a switch to HSEsol-3c
    # defaults to its XLGRID, since the parent's grid was chosen for another
    # functional
    default_choice = grid_map.get(current_grid, "4")
    if functional == "HSESOL3C" and str(parent_functional or "").upper() != "HSESOL3C":
        default_choice = "4"
    
    # Ask, with the parent's grid as the default (and labeled as such in
    # the menu). This used to return the default without asking, so the grid
    # could not be changed here.
    return configure_dft_grid(functional, shared_mode, default=default_choice)


def _tolerance_presets(calculation_type: Optional[str] = "SP") -> Dict[str, Tuple[str, Any]]:
    """Each SCF level a ``calculation_type`` menu offers, as (TOLINTEG, TOLDEE)
    for that type (no Loose for FREQ)."""
    return {level: tuple(scf_tolerances(level, calculation_type).values())
            for level in scf_levels(calculation_type)}


# The SP/OPT/FREQ tolerance-menu choice matching a parent's TOLINTEG/TOLDEE
# (d12_constants.scf_preset_for, which the Setup form uses too).
_tolerance_preset_for = scf_preset_for


def configure_tolerances_with_defaults(current_tolerances: Dict[str, Any], 
                                      shared_mode: bool = False, 
                                      calculation_type: str = None) -> Dict[str, Any]:
    """Wrapper for configure_tolerances that shows current settings as defaults"""
    # Extract current values
    current_toldee = current_tolerances.get('TOLDEE', current_tolerances.get('toldee', 7))
    current_tolinteg = current_tolerances.get('TOLINTEG', current_tolerances.get('tolinteg', '7 7 7 7 14'))
    
    # Convert tolinteg to string if it's a list
    if isinstance(current_tolinteg, list):
        current_tolinteg = ' '.join(map(str, current_tolinteg))
    
    # Determine which preset matches current settings (else Custom)
    default_choice = next((level for level, (tolinteg, toldee)
                           in _tolerance_presets(calculation_type).items()
                           if current_tolinteg == tolinteg and current_toldee == toldee), "4")
    
    # Print current settings
    print("\n=== SCF CONVERGENCE SETTINGS ===")
    print(f"Current settings: TOLINTEG: {current_tolinteg}, TOLDEE: {current_toldee}")
    
    # Menu-based selection
    if calculation_type == "FREQ":
        print("\nSelect SCF convergence level (FREQ calculations require tighter tolerances):")
        print(f"1: Standard - {describe_scf_preset('1')}")
        print(f"2: Tight - {describe_scf_preset('2')}")
        print(f"3: Very tight - {describe_scf_preset('3')} (default for FREQ)")
        print("4: Custom (keep current or enter new values)")
        
        choice = input(f"Select tolerance level (1-4) [{default_choice}]: ").strip()
        invalid = 0
        while choice == "0":
            invalid = freq_loose_rejected(invalid, f"Select tolerance level (1-4) [{default_choice}]: ", "4")
            print("Loose (0) is not offered for frequency calculations; choose 1-4.")
            try:
                choice = input(f"Select tolerance level (1-4) [{default_choice}]: ").strip()
            except EOFError:
                freq_answers_ended(invalid, f"Select tolerance level (1-4) [{default_choice}]: ", "4")
                raise
        if not choice:
            choice = default_choice
    else:
        # SP/OPT calculations
        print("\nSelect SCF convergence level:")
        print(f"0: Loose - {describe_scf_preset('0', calculation_type)} (CRYSTAL23's own defaults)")
        print(f"1: Standard - {describe_scf_preset('1')} (default for OPT/SP)")
        print(f"2: Tight - {describe_scf_preset('2')} (higher precision)")
        print(f"3: Very tight - {describe_scf_preset('3')} (ultra-high precision)")
        print("4: Custom (keep current or enter new values)")

        choice = input(f"Select tolerance level (0-4) [{default_choice}]: ").strip()
        if not choice:
            choice = default_choice

    # Process the choice
    tolerances = {}
    if choice in scf_levels(calculation_type):
        tolerances.update(scf_tolerances(choice, calculation_type))
    elif choice == "4":
        # Custom - show current values as defaults
        print("\nEnter custom tolerance values (press Enter to keep current):")
        
        # TOLINTEG
        tolinteg_input = input(f"TOLINTEG [{current_tolinteg}]: ").strip()
        if tolinteg_input:
            tolerances["TOLINTEG"] = tolinteg_input
        else:
            tolerances["TOLINTEG"] = current_tolinteg
        
        # TOLDEE
        toldee_input = input(f"TOLDEE [{current_toldee}]: ").strip()
        if toldee_input:
            try:
                tolerances["TOLDEE"] = int(toldee_input)
            except ValueError:
                print(f"Invalid input, keeping current value of {current_toldee}")
                tolerances["TOLDEE"] = current_toldee
        else:
            tolerances["TOLDEE"] = current_toldee
    
    return tolerances


# Direct SCF's No for a spin-orbit (two-component) deck: CRYSTAL23's two-component SCF keyword list (manual ch. 6,
# p. 166) has SCFDIR and no NODIRECT, and soc_ecp refuses a deck with it; GUI Setup grays the choice with these words
SOC_SCFDIR_ONLY = "a two-component (SOC) SCF takes SCFDIR only (CRYSTAL23 manual ch. 6, p. 166)"


def ppan_default(options: Dict[str, Any]) -> bool:
    """The PPAN answer's default when scf_settings names none: a parsed parent deck's (mulliken_analysis False
    when it has no PPAN, CRYSTALOptToD12.keep_parent_ppan), else yes."""
    return bool((options or {}).get("mulliken_analysis", True))


def configure_scf_settings_with_defaults(current_scf: Dict[str, Any], 
                                       shared_mode: bool = False, parent_ppan: bool = True) -> Dict[str, Any]:
    """Wrapper for configure_scf_settings that shows current settings as defaults"""
    # Extract current values
    current_maxcycle = current_scf.get('maxcycle', 800)
    current_fmixing = current_scf.get('fmixing', 30)
    current_method = current_scf.get('method', 'DIIS')
    current_ppan = current_scf.get('ppan', parent_ppan)
    current_biposize = current_scf.get('biposize', 110000000)
    current_exchsize = current_scf.get('exchsize', 110000000)
    
    scf_settings = {}
    
    print("\n=== SCF SETTINGS ===")
    print(f"Current settings: Method={current_method}, MAXCYCLE={current_maxcycle}, FMIXING={current_fmixing}%")
    
    # MAXCYCLE
    print("\nMaximum SCF cycles:")
    print("  - Default: 800 (recommended)")
    print("  - Increase for difficult convergence")
    
    maxcycle_input = input(f"MAXCYCLE [{current_maxcycle}]: ").strip()
    if maxcycle_input:
        try:
            scf_settings["maxcycle"] = int(maxcycle_input)
        except ValueError:
            print(f"Invalid input, using current value of {current_maxcycle}")
            scf_settings["maxcycle"] = current_maxcycle
    else:
        scf_settings["maxcycle"] = current_maxcycle
    
    # FMIXING
    print("\nFMIXING percentage:")
    print("  - Controls mixing of old and new density matrices")
    print("  - Default: 30 (30%)")
    print("  - Lower values = more stable but slower convergence")
    
    fmixing_input = input(f"FMIXING [{current_fmixing}]: ").strip()
    if fmixing_input:
        try:
            fmixing = int(fmixing_input)
            if 0 <= fmixing <= 100:
                scf_settings["fmixing"] = fmixing
            else:
                print(f"Value out of range, using current value of {current_fmixing}")
                scf_settings["fmixing"] = current_fmixing
        except ValueError:
            print(f"Invalid input, using current value of {current_fmixing}")
            scf_settings["fmixing"] = current_fmixing
    else:
        scf_settings["fmixing"] = current_fmixing
    
    # SCF method
    print("\nSCF method:")
    print("  1. DIIS (default - fastest convergence)")
    print("  2. Broyden (alternative for difficult cases)")
    
    current_method_choice = "1" if current_method == "DIIS" else "2"
    method_choice = input(f"Select method (1-2) [{current_method_choice}]: ").strip()
    if not method_choice:
        method_choice = current_method_choice
        
    if method_choice == "1":
        scf_settings["method"] = "DIIS"
    else:
        scf_settings["method"] = "BROYDEN"
    
    # PPAN
    current_ppan_str = "yes" if current_ppan else "no"
    ppan_input = yes_no_prompt(f"Enable PPAN (Mulliken population analysis)?", current_ppan_str)
    scf_settings["ppan"] = ppan_input
    
    # BIPOSIZE/EXCHSIZE
    if yes_no_prompt("\nModify memory settings (BIPOSIZE/EXCHSIZE)?", "no"):
        print(f"\nCurrent: BIPOSIZE={current_biposize}, EXCHSIZE={current_exchsize}")
        print("Default: 110000000 (for large systems)")
        
        biposize_input = input(f"BIPOSIZE [{current_biposize}]: ").strip()
        if biposize_input:
            try:
                scf_settings["biposize"] = int(biposize_input)
            except ValueError:
                print(f"Invalid input, using current value of {current_biposize}")
                scf_settings["biposize"] = current_biposize
        else:
            scf_settings["biposize"] = current_biposize
        
        exchsize_input = input(f"EXCHSIZE [{current_exchsize}]: ").strip()
        if exchsize_input:
            try:
                scf_settings["exchsize"] = int(exchsize_input)
            except ValueError:
                print(f"Invalid input, using current value of {current_exchsize}")
                scf_settings["exchsize"] = current_exchsize
        else:
            scf_settings["exchsize"] = current_exchsize
    
    return scf_settings


def configure_spin_polarization_with_defaults(current_settings: Dict[str, Any], 
                                             shared_mode: bool = False) -> Dict[str, Any]:
    """Wrapper for configure_spin_polarization that shows current settings as defaults"""
    # Extract current values
    current_spin = current_settings.get('spin_polarized', current_settings.get('is_spin_polarized', True))
    current_spinlock = current_settings.get('spinlock', 0)
    
    spin_config = {}
    
    print("\n=== SPIN POLARIZATION ===")
    print(f"Current setting: Spin polarization = {'Yes' if current_spin else 'No'}")
    
    default_spin = "yes" if current_spin else "no"
    use_spin = yes_no_prompt(
        "Use spin-polarized calculation?",
        default_spin
    )
    
    spin_config["spin_polarized"] = use_spin
    
    if use_spin:
        print(f"\nCurrent SPINLOCK: {current_spinlock}")
        print("SPINLOCK options (number of unpaired electrons, nα-nβ):")
        print("  - Enter 0 for automatic spin optimization")
        print("  - Enter positive integer for fixed spin multiplicity (e.g., 2 for triplet)")
        print("  - Enter a negative integer for a net beta-electron excess")
        print("    (this is a CELL TOTAL, not an ordering: CRYSTAL has no way to")
        print("     express an antiferromagnetic sublattice from SPINLOCK alone)")
        
        spinlock_input = input(f"SPINLOCK value (nα-nβ) [{current_spinlock}]: ").strip()
        if spinlock_input:
            try:
                spin_config["spinlock"] = int(spinlock_input)
            except ValueError:
                print(f"Invalid input, using current value of {current_spinlock}")
                spin_config["spinlock"] = current_spinlock
        else:
            spin_config["spinlock"] = current_spinlock
    
    return spin_config


def configure_smearing_with_defaults(current_settings: Dict[str, Any], 
                                   temp_kelvin: float = 298.15,
                                   shared_mode: bool = False) -> Dict[str, Any]:
    """Wrapper for configure_smearing that shows current settings as defaults"""
    # Extract current values
    current_use_smearing = current_settings.get('use_smearing', current_settings.get('smearing', False))
    # a parent without smearing carries smearing_width None (or 0): 0.01 Ha
    try:
        current_width = float(current_settings.get('smearing_width') or 0.01)
    except (TypeError, ValueError):
        current_width = 0.01
    
    smearing_config = {}
    
    print("\n=== FERMI SMEARING ===")
    print(f"Current setting: Smearing = {'Yes' if current_use_smearing else 'No'}")
    if current_use_smearing:
        print(f"Current smearing width: {current_width} Ha")
    
    default_smearing = "yes" if current_use_smearing else "no"
    use_smearing = yes_no_prompt(
        "Use Fermi smearing? (recommended for metals)",
        default_smearing
    )
    
    smearing_config["use_smearing"] = use_smearing
    
    if use_smearing:
        print("\nSmearing width options:")
        print("  1. Default (0.01 Ha)")
        print("  2. Temperature-based")
        print("  3. Custom value")
        
        # Determine current choice
        if abs(current_width - 0.01) < 1e-6:
            current_choice = "1"
        else:
            current_choice = "3"
        
        choice = input(f"Select option (1-3) [{current_choice}]: ").strip()
        if not choice:
            choice = current_choice
        
        if choice == "1":
            smearing_config["smearing_width"] = 0.01
        elif choice == "2":
            temp_input = input(f"Enter temperature in Kelvin [{temp_kelvin}]: ").strip()
            if temp_input:
                try:
                    temp = float(temp_input)
                    # Convert temperature to Hartree (kT)
                    # 1 Ha = 315775 K
                    smearing_config["smearing_width"] = temp / 315775.0
                except ValueError:
                    print(f"Invalid input, using {temp_kelvin} K")
                    smearing_config["smearing_width"] = temp_kelvin / 315775.0
            else:
                smearing_config["smearing_width"] = temp_kelvin / 315775.0
        else:
            width_input = input(f"Enter smearing width in Hartree [{current_width}]: ").strip()
            if width_input:
                try:
                    smearing_config["smearing_width"] = float(width_input)
                except ValueError:
                    print(f"Invalid input, using current value of {current_width}")
                    smearing_config["smearing_width"] = current_width
            else:
                smearing_config["smearing_width"] = current_width
    else:
        smearing_config["smearing_width"] = 0.0
    
    return smearing_config


def _menu_lists_functional(functional: str) -> bool:
    """True when the functional (without a -D3 suffix) is on MACE's menus."""
    base = functional.replace("-D3", "").replace("-D4", "")
    return any(base in cat["functionals"] for cat in FUNCTIONAL_CATEGORIES.values())


def _functional_unknown(options: Dict[str, Any]) -> bool:
    """True when the parent is a DFT run whose functional was not identified."""
    if options.get("functional"):
        return False
    method = options.get("method_type") or options.get("method") or "DFT"
    return method != "HF"


def unrecognised_functional_message(options: Dict[str, Any]) -> str:
    """Say what the parent's functional was, for the prompt and the warning."""
    raw = options.get("unrecognised_functional")
    if raw and options.get("unrecognised_functional_source") == "output":
        return (f"The parent's functional {raw} (as printed in its output) does "
                f"not match a CRYSTAL23 functional keyword.")
    if raw:
        return f"The parent's functional '{raw}' is not a CRYSTAL23 functional keyword."
    return "The parent's functional could not be identified."


def _forget_unrecognised_functional(options: Dict[str, Any]) -> None:
    options.pop("unrecognised_functional", None)
    options.pop("unrecognised_functional_source", None)


_SCRATCH_CACHE: Dict[str, Any] = {}


def scratch_defaults() -> Dict[str, Any]:
    """The functional and basis set for a deck that has no parent value:
    a project folder's mace-folder.toml [setup] (or, under mace gui's
    Calculation Setup, the GUI's settings), checked against the menus.
    {"functional": (name, d3 or None, source), "basis_set": (name, source)};
    {} without them, so every built-in default stays as it is. Read once."""
    if "v" in _SCRATCH_CACHE:
        return _SCRATCH_CACHE["v"]
    out: Dict[str, Any] = {}
    from mace.utils import folder_settings
    try:
        got = folder_settings.setup_defaults()
    except Exception:            # a folder file that cannot be read: the built-in defaults
        got = {}
    if "functional" in got:
        name, src = got["functional"]
        d3 = name.upper().endswith("-D3")
        base = name[:-3] if d3 else name
        hf = base in FUNCTIONAL_CATEGORIES.get("HF", {}).get("functionals", [])
        if (not hf and _menu_lists_functional(base) and (d3 and base in D3_FUNCTIONALS
                                                         or _written_functional_is_valid(base, False))):
            out["functional"] = (base, True if d3 else None, src)
        else:
            print(f"MACE: the default functional {name} from {src} is not a DFT functional MACE's menus "
                  f"offer{' with D3' if d3 else ''}; using the built-in default")
    if "basis_set" in got:
        name, src = got["basis_set"]
        match = next((k for k in INTERNAL_BASIS_SETS if k.upper() == name.upper()), None)
        if match:
            out["basis_set"] = (match, src)
        else:
            print(f"MACE: the default basis set {name} from {src} is not one of CRYSTAL23's internal basis "
                  f"sets; using the built-in default")
    _SCRATCH_CACHE["v"] = out
    return out


def fallback_functional() -> str:
    """The functional used when a parent's functional cannot be used and the
    user names none: the folder's default (mace-folder.toml) or HSE06."""
    f = scratch_defaults().get("functional")
    return f[0] if f else UNRECOGNISED_FUNCTIONAL_FALLBACK


def _set_fallback_functional(options: Dict[str, Any], use_d3: bool) -> None:
    fallback = fallback_functional()
    if use_d3 and fallback not in D3_FUNCTIONALS:
        use_d3 = False
    options["method"] = "DFT"
    options["method_type"] = "DFT"
    options["functional"] = fallback + ("-D3" if use_d3 else "")
    options["dft_functional"] = options["functional"]
    options["dispersion"] = use_d3
    options["use_dispersion"] = use_d3


def ensure_known_functional(options: Dict[str, Any]) -> Dict[str, Any]:
    """Non-interactive resolution of a parent functional MACE could not use.

    For the paths that must not ask (--non-interactive, "use these exact
    settings", a config file that names no functional): print a warning and
    use HSE06, with D3 when the parent had dispersion. Does nothing when the
    functional is known.
    """
    if _functional_unknown(options):
        use_d3 = bool(options.get("dispersion"))
        _set_fallback_functional(options, use_d3)
        print(f"\nWARNING: {unrecognised_functional_message(options)} "
              f"Using {options['functional']} instead.")
    _forget_unrecognised_functional(options)
    return options


def _written_functional_is_valid(functional: str, use_dispersion: bool) -> bool:
    """True when the writer turns this functional into valid CRYSTAL23 input.

    The DFT block is rendered as the deck writer would write it, and its
    functional record must be a CRYSTAL23 functional keyword (manual sec. 4.1,
    5.1, 5.3-5.4) or an EXCHANGE/CORRELAT pair. The writer writes some MACE
    names as another keyword (PBESOL -> PBESOLXC, mPW1PW91 with D3 ->
    PW1PW-D3) or as a pair (PWGGA, VBH, WCGGA), and others as typed: "B97"
    comes out bare, which CRYSTAL23 rejects (B97-D3 is a keyword; B97 is
    not an EXCHANGE choice either). Bare "PBE" is accepted by CRYSTAL23.
    """
    import io
    from .d12_writer import write_dft_section
    buf = io.StringIO()
    write_dft_section(buf, functional, use_dispersion, "DEFAULT", False)
    body = buf.getvalue().split()[1:-1]  # between DFT and ENDDFT
    if not body:
        return False
    return body[0] == "EXCHANGE" or crystal23_functional_keyword(body[0]) is not None


def _replacement_functional_name(answer: str) -> Optional[str]:
    """The functional to use for an answer typed at the replacement prompt.

    Accepted: a CRYSTAL23 functional keyword or HF method, or a MACE menu name
    the writer turns into valid CRYSTAL23 input. None otherwise.
    """
    keyword = crystal23_functional_keyword(answer, allow_hf=True)
    if keyword:
        return mace_functional_name(keyword) or keyword
    name = mace_functional_name(answer)
    if name and _written_functional_is_valid(name, name.upper().endswith("-D3")):
        return name
    return None


# Functional keywords that must be followed by a value record (manual sec.
# 4.1): written alone they stop CRYSTAL23 with "DFTINP FORMAT ERROR".
_FUNCTIONALS_WITH_A_RECORD = {
    "LSRSH-PBE": ("omega cSR cLR", 3, "0.11 0.25 0.00001 is HSE06; cSR and "
                  "cLR may be small but not zero"),
}


def _ask_functional_record(keyword: str) -> Optional[str]:
    """Ask for the value record a functional keyword needs; None if not given."""
    fields, count, example = _FUNCTIONALS_WITH_A_RECORD[keyword.upper()]
    answer = input(f"{keyword} needs one record: {fields} ({example}): ").strip()
    try:
        values = [float(x) for x in answer.split()]
    except ValueError:
        values = []
    if len(values) != count:
        print(f"{keyword} needs {count} numbers ({fields}); choose again.")
        return None
    return answer


def _ask_for_replacement_functional(options: Dict[str, Any]) -> Optional[str]:
    """Ask for a functional to replace one the parent had that is unusable.

    Returns the functional typed (validated), "" for the default (HSE06, or
    a project folder's), or None when the user asks for the menus instead.
    """
    fallback = fallback_functional()
    print(f"\n{unrecognised_functional_message(options)}")
    while True:
        answer = input(
            f"Enter another functional, 'm' to choose from the menu, "
            f"or press Enter to use {fallback}: "
        ).strip()
        if not answer:
            return ""
        if answer.lower() in ("m", "menu"):
            return None
        chosen = _replacement_functional_name(answer)
        if chosen and chosen.upper() in _FUNCTIONALS_WITH_A_RECORD:
            record = _ask_functional_record(chosen)
            if record:
                options["custom_functional"] = [chosen, record]
                return CUSTOM_FUNCTIONAL
            continue
        if chosen:
            return chosen
        hint = ""
        d3_form = crystal23_functional_keyword(answer + "-D3")
        if d3_form:
            hint = f" {d3_form} is."
        _note_refused()
        print(f"'{answer}' is not a CRYSTAL23 functional keyword.{hint} Enter one "
              f"such as HSE06, PBE0, B3LYP or HSEsol, 'm' for the menu, or "
              f"press Enter to use {fallback}.")


def _apply_replacement_functional(options: Dict[str, Any], chosen: str) -> None:
    """Set the functional typed at the unrecognized-functional prompt."""
    parent_d3 = bool(options.get("dispersion"))
    base = chosen[:-3] if chosen.upper().endswith("-D3") else chosen
    if chosen in FUNCTIONAL_CATEGORIES["HF"]["functionals"]:
        options["method"] = "HF"
        options["method_type"] = "HF"
        options["functional"] = chosen
        options["hf_method"] = chosen
        options["dispersion"] = False
        options["use_dispersion"] = False
        return
    options["method"] = "DFT"
    options["method_type"] = "DFT"
    options["functional"] = chosen
    if chosen == CUSTOM_FUNCTIONAL:
        # A keyword with its value record (LSRSH-PBE), written as records
        options["dispersion"] = False
        options["use_dispersion"] = False
        options["dft_functional"] = chosen
        return
    if chosen != base:
        # Typed with its -D3 suffix: that is the answer to the D3 question.
        options["dispersion"] = True
        options["use_dispersion"] = True
    elif chosen in D3_FUNCTIONALS:
        use_d3 = yes_no_prompt(f"\nAdd D3 dispersion correction to {chosen}?",
                               "yes" if parent_d3 else "no")
        options["dispersion"] = bool(use_d3)
        options["use_dispersion"] = bool(use_d3)
        # mPW1PW91 with D3 is written as the keyword PW1PW-D3; the name
        # "mPW1PW91-D3" would be written as typed, which is not a keyword.
        if use_d3 and _written_functional_is_valid(chosen + "-D3", True):
            options["functional"] += "-D3"
    else:
        options["dispersion"] = False
        options["use_dispersion"] = False
    if chosen.upper().endswith("3C"):
        options["is_3c_method"] = True
    options["dft_functional"] = options["functional"]


# The method section as Setup shows it (rounds 53, 58, 59): the method type first (Post-HF shown for later),
# the DFT categories in Jacob's-ladder order with the 3c composites last, and the Hartree-Fock methods in two
# groups. mace/codes/labels.py (METHOD_TYPES, DFT_GROUPS, HF_GROUPS) holds the same texts for every code
# (tests/test_ux_contract.py compares them); d12_constants' tables are unchanged.
METHOD_TYPE_OPTIONS = (("1", "Hartree-Fock (HF)"), ("2", "Density Functional Theory (DFT)"), ("3", "Post-HF"))
POSTHF_REASON = "later"
DFT_ORDER = ("LDA", "GGA", "MGGA", "HYBRID", "3C")
#: a category's name as the menus show it, where it differs from FUNCTIONAL_CATEGORIES' name
GROUP_DISPLAY = {"3C": "Composite (3c)"}
#: the Hartree-Fock categories: (name, description, members of FUNCTIONAL_CATEGORIES["HF"])
HF_GROUPS = (
    (FUNCTIONAL_CATEGORIES["HF"]["name"], FUNCTIONAL_CATEGORIES["HF"]["description"], ("RHF", "UHF")),
    ("Composite (3c)", "HF composite methods with semi-classical corrections (require specific basis sets)",
     ("HF3C", "HFSOL3C")),
)
#: the dimensionality as every code's list says it (round 58 Q-UX2, labels.DIMENSIONALITY_LABELS), then CRYSTAL's
#: keyword: the settings summaries' line (the menu's lines say the same)
DIMENSIONALITY_SHOWN = {"CRYSTAL": "3D (bulk): CRYSTAL", "SLAB": "2D (slab): SLAB", "POLYMER": "1D (polymer): POLYMER",
                        "MOLECULE": "0D (molecule): MOLECULE"}
#: the question's entries 1 to 4, in their order
DIMENSIONALITY_KINDS = ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE")
_KIND_N = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}


def dimensionality_shown(kind: str, detected: Optional[str] = None) -> str:
    """``2D (slab): SLAB``; the folder's one detected kind marked as the three codes' lists mark it,
    ``2D (slab) (detected): SLAB`` (``mace.codes.labels.dimensionality_label``), then CRYSTAL's keyword."""
    from mace.codes.labels import dimensionality_label
    return "%s: %s" % (dimensionality_label(_KIND_N[kind], _KIND_N.get(detected)), kind)


def dimensionality_line(detected: Optional[List[str]] = None, given: Optional[str] = None) -> str:
    """What the defaults screen and the summary say of the dimensionality: a ``given`` kind (--dimensionality) as
    it is; ``detected`` (the kind each CIF of the folder detects as, NewCifToD12.detected_kinds) one kind marked
    detected, or "detected per file" when they differ; an empty list (no CIF read: --explain-defaults) the rule;
    None (a caller that reads no CIF) 3D, as 1.1.6 said."""
    if given:
        return DIMENSIONALITY_SHOWN.get(given, given)
    if detected is None:
        return DIMENSIONALITY_SHOWN["CRYSTAL"]
    kinds = set(detected)
    if not kinds:
        return "detected from each CIF's vacuum"
    if len(kinds) == 1:
        kind = kinds.pop()
        return dimensionality_shown(kind, kind)
    return "detected per file"


def _group_name(cat: str) -> str:
    return GROUP_DISPLAY.get(cat, FUNCTIONAL_CATEGORIES[cat]["name"])


# The functional named at the method or family prompt: (family key or "HF", its number in that family's
# list, the name). The functional says its method and family, so the questions after it are not asked.
_TYPED_FUNCTIONAL: Dict[str, Any] = {}


def _named_functional(text: str):
    t = text.strip().lower()
    if not t or t.isdigit():
        return None
    for fam in ("LDA", "GGA", "HYBRID", "MGGA", "3C", "HF"):
        for i, name in enumerate(FUNCTIONAL_CATEGORIES[fam]["functionals"], 1):
            if name.lower() == t:
                return fam, i, name
    return None


def _alias_method(text: str):
    hit = _named_functional(text)
    if hit is None:
        return None
    _TYPED_FUNCTIONAL["hit"] = hit
    return "1" if hit[0] == "HF" else "2"


def _alias_family(text: str):
    hit = _named_functional(text)
    if hit is None or hit[0] == "HF":
        return None
    _TYPED_FUNCTIONAL["hit"] = hit
    return str(DFT_ORDER.index(hit[0]) + 1)


def _alias_hf_group(text: str):
    hit = _named_functional(text)
    if hit is None or hit[0] != "HF":
        return None
    _TYPED_FUNCTIONAL["hit"] = hit
    return next(str(i) for i, g in enumerate(HF_GROUPS, 1) if hit[2] in g[2])


def configure_method(options: Dict[str, Any], from_parent: bool = True, *,
                     hf_default: Optional[str] = None) -> Dict[str, Any]:
    """Configure method type and functional

    from_parent is False for a deck built from scratch (a CIF): there is no
    parent functional to identify, so the menus are shown and D3 defaults
    to yes, as in 1.1.1.

    A functional typed at the method prompt (or the family prompt) is taken
    for what it says: its method and family are not asked again. Numbers
    answer the menus as before.

    hf_default is the Hartree-Fock method Enter picks when there is no
    parent method to keep (the workflow planner passes its spin default's
    UHF). None: UHF with spin on, RHF with it off (round 74, H1); before
    spin is asked (a deck from a CIF) the default is UHF, the spin-polarized
    default, and resolve_hf_default settles an Enter there once spin is known.
    """
    _TYPED_FUNCTIONAL.clear()
    _CHOICE_ALIASES["Select method type"] = _alias_method
    _CHOICE_ALIASES["Select functional category"] = _alias_family
    _CHOICE_ALIASES["Select Hartree-Fock category"] = _alias_hf_group
    try:
        return _configure_method(options, from_parent, hf_default)
    finally:
        _TYPED_FUNCTIONAL.clear()
        _CHOICE_ALIASES.pop("Select method type", None)
        _CHOICE_ALIASES.pop("Select functional category", None)
        _CHOICE_ALIASES.pop("Select Hartree-Fock category", None)


#: set by configure_method when Enter took the Hartree-Fock default before spin was asked (round 74, H1)
HF_DEFAULT_PENDING = "hf_default_pending"


def _spin_known(options: Dict[str, Any]) -> Optional[bool]:
    """The spin state the options already say (a parent's, a project folder's), else None."""
    for key in ("spin_polarized", "is_spin_polarized"):
        if options.get(key) is not None:
            return bool(options[key])
    return None


def resolve_hf_default(options: Dict[str, Any]) -> Dict[str, Any]:
    """Settle a Hartree-Fock default taken before spin was asked: UHF stays with spin on, RHF with it
    off (round 74, H1). A method the user typed is never switched. Returns ``options``."""
    if options.pop(HF_DEFAULT_PENDING, False) and _spin_known(options) is False:
        options["functional"] = options["hf_method"] = "RHF"
        print("\nHartree-Fock method: RHF (the default without spin polarization)")
    return options


def _hf_method_choice(prompt: str, hf_options, default: str):
    """get_user_choice, and whether a blank answer took the default (the Hartree-Fock method: a default
    taken before spin is asked is settled later, resolve_hf_default; a typed answer never is)."""
    from .d12_constants import stop_if_out_of_step
    keys = [key for key, _ in hf_options]
    answer = _nav_read(f"{prompt} (default: {default}): ", valid_set=keys).strip()
    invalid = 0
    while (answer or default) not in keys:
        invalid += 1
        stop_if_out_of_step(invalid, prompt, f"one of {', '.join(keys)}")
        print(f"Invalid input. Please choose from: {', '.join(keys)}")
        answer = _nav_read(f"{prompt} (default: {default}): ", valid_set=keys).strip()
    return answer or default, not answer


def _configure_method(options: Dict[str, Any], from_parent: bool = True,
                      hf_default: Optional[str] = None) -> Dict[str, Any]:
    """configure_method's menus (see there)."""
    parent_functional_unknown = from_parent and _functional_unknown(options)

    method_options = list(METHOD_TYPE_OPTIONS)

    # Determine default based on current settings
    current_method = options.get("method_type", options.get("method", "DFT"))
    # The key can be present as None when the parent's functional was not recognized.
    current_functional = options.get("functional") or ""
    
    # Set default based on current method
    if current_method == "HF" or current_functional in ["RHF", "UHF", "HF3C", "HFSOL3C"]:
        method_default = "1"
    else:
        method_default = "2"
    
    print("\nSelect method type:")
    for key, desc in method_options:
        print(f"{key}. {desc}" + (f" (not available: {POSTHF_REASON})" if key == "3" else ""))
    print("(or type a functional's name, e.g. PBE0: its method and family follow)")

    method_choice = get_user_choice("Select method type", method_options, method_default)
    invalid = 0
    while method_choice == "3":
        # Post-HF is listed for later: say so and ask again (piped answers that keep
        # choosing it stop as any menu's do, freq_loose_rejected -> stop_if_out_of_step)
        print(f"Post-HF is not available: {POSTHF_REASON}")
        invalid = freq_loose_rejected(invalid, "Select method type", "2")
        method_choice = get_user_choice("Select method type", method_options, method_default)

    if method_choice == "1":
        options["method"] = "HF"  # Added for compatibility
        options["method_type"] = "HF"
        # Select HF variant: its category (Hartree-Fock Methods or Composite (3c)), then the method
        hf_descriptions = FUNCTIONAL_CATEGORIES["HF"]["descriptions"]
        hf_options = []

        named = _TYPED_FUNCTIONAL.pop("hit", None)
        if named and named[0] == "HF":
            print(f"\nHartree-Fock method: {named[2]}")
            chosen_hf = named[2]
        else:
            # Determine defaults based on current functional
            group_default = next((str(i) for i, g in enumerate(HF_GROUPS, 1) if current_functional in g[2]), "1")
            print("\nAvailable Hartree-Fock categories:")
            for i, (name, desc, _) in enumerate(HF_GROUPS, 1):
                print(f"{i}. {name}")
                print(f"   {desc}")
            print("(or type a method's name, e.g. UHF or HF3C)")
            group_choice = get_user_choice("Select Hartree-Fock category",
                                           [(str(i), g[0]) for i, g in enumerate(HF_GROUPS, 1)], group_default)
            group_name, _, members = HF_GROUPS[int(group_choice) - 1]
            named = _TYPED_FUNCTIONAL.pop("hit", None)          # typed at the category prompt
            if named and named[0] == "HF":
                chosen_hf = named[2]
            else:
                # the parent's method; else (Hartree-Fock Methods) UHF with spin on, RHF with it off
                # (round 74, H1; spin not asked yet: on, its default); the composites' first entry
                spin = _spin_known(options)
                by_spin = hf_default or ("RHF" if spin is False else "UHF")
                if current_functional in members:
                    hf_choice_default = str(members.index(current_functional) + 1)
                elif by_spin in members:
                    hf_choice_default = str(members.index(by_spin) + 1)
                else:
                    hf_choice_default = "1"
                print(f"\nAvailable {group_name}:")
                for i, method in enumerate(members, 1):
                    desc = hf_descriptions[method]
                    print(f"{i}: {method} - {desc}")
                    hf_options.append((str(i), f"{method} - {desc}"))
                if current_functional not in members and members[int(hf_choice_default) - 1] == "UHF":
                    print("Default: UHF (spin-polarized default)")
                hf_choice, took_default = _hf_method_choice("Select Hartree-Fock method", hf_options,
                                                            hf_choice_default)
                chosen_hf = members[int(hf_choice) - 1]
                if took_default and spin is None and hf_default is None and not from_parent \
                        and current_functional not in members:
                    options[HF_DEFAULT_PENDING] = True
        options["functional"] = chosen_hf
        options["hf_method"] = options["functional"]  # Added for compatibility
    else:
        options["method"] = "DFT"  # Added for compatibility
        options["method_type"] = "DFT"
        
        # A name the parser kept that the menus do not list and CRYSTAL23
        # does not know (e.g. LDA, which is only an EXCHANGE record): it
        # cannot be kept, so it is treated like any unknown functional.
        custom_records = (options.get("custom_functional")
                          if current_functional == CUSTOM_FUNCTIONAL else None)
        # Likewise a menu name the writer cannot turn into valid input:
        # a -D3 form of a functional the manual has no D3 parameters for
        # (SCAN-D3, PBESOL-D3, PBESOL0-D3), which CRYSTAL23 does not accept.
        listed_and_writable = (
            _menu_lists_functional(current_functional)
            and _written_functional_is_valid(
                current_functional, current_functional.upper().endswith("-D3")))
        if (current_functional and not custom_records
                and not listed_and_writable
                and not crystal23_functional_keyword(current_functional)):
            options["unrecognised_functional"] = current_functional
            options["unrecognised_functional_source"] = "input"
            options["functional"] = None
            current_functional = ""
            parent_functional_unknown = True

        # The parent ran a functional MACE could not identify (e.g. B2PLYP,
        # which is not a CRYSTAL23 keyword). Say so, and let the user name
        # another one instead of silently taking the menu default.
        if parent_functional_unknown:
            replacement = _ask_for_replacement_functional(options)
            if replacement == "":
                parent_d3 = bool(options.get("dispersion"))
                use_d3 = yes_no_prompt(
                    f"\nAdd D3 dispersion correction to {fallback_functional()}?",
                    "yes" if parent_d3 else "no")
                _set_fallback_functional(options, bool(use_d3))
                print(f"\nWARNING: {unrecognised_functional_message(options)} "
                      f"Using {options['functional']} instead.")
                _forget_unrecognised_functional(options)
                return options
            if replacement:
                _apply_replacement_functional(options, replacement)
                _forget_unrecognised_functional(options)
                return options
            # None: the user asked for the menus.
            _forget_unrecognised_functional(options)

        # Select functional category (excluding HF): Jacob's-ladder order, the 3c composites last (round 59)
        ordered_categories = list(DFT_ORDER)
        cat_options = []

        # Determine current functional's category
        cat_default = str(ordered_categories.index("HYBRID") + 1)  # Default to HYBRID
        listed = False
        if current_functional:
            # Strip dispersion suffix if present
            base_functional = current_functional.replace("-D3", "").replace("-D4", "")
            for i, cat in enumerate(ordered_categories, 1):
                if base_functional in FUNCTIONAL_CATEGORIES[cat]["functionals"]:
                    cat_default = str(i)
                    listed = True
                    break
        
        # a functional typed at the method prompt says its family: the family menu is not shown
        named = _TYPED_FUNCTIONAL.get("hit")
        if not named:
            print("\nAvailable functional categories:")
        for i, cat in enumerate(ordered_categories, 1):
            cat_info = FUNCTIONAL_CATEGORIES[cat]
            if not named:
                print(f"{i}. {_group_name(cat)}")
                print(f"   {cat_info['description']}")
                # Show appropriate examples for each category
                if cat == "HYBRID":
                    print(f"   Examples: B3LYP, PBE0, HSE06, LC-wPBE")
                elif cat == "3C":
                    print(f"   Examples: PBEH3C, HSE3C, B973C")
                else:
                    print(f"   Examples: {', '.join(cat_info['functionals'][:4])}")
            cat_options.append((str(i), cat))
        if not named:
            print("(or type a functional's name, e.g. PBE0)")

        # A CRYSTAL23 functional keyword the menus do not list (e.g. SOGGA11),
        # or the parent's own EXCHANGE/CORRELAT/HYBRID definition: keeping it
        # is the default, so a blank answer does not swap it for the hybrid
        # menu's HSE06 (or a user-defined hybrid for the GGA its EXCHANGE
        # record names).
        keep_key = None
        if current_functional and not listed and method_default == "2":
            keep_key = str(len(ordered_categories) + 1)
            shown = (describe_custom_functional(custom_records)
                     if custom_records else current_functional)
            if custom_records and options.get("custom_dftd3"):
                shown += " / DFTD3 block"
            print(f"{keep_key}. Keep the parent's functional ({shown})")
            cat_options.append((keep_key, "KEEP"))
            cat_default = keep_key

        if named:
            cat_choice = str(ordered_categories.index(named[0]) + 1)
            print(f"\nFunctional: {named[2]} ({_group_name(named[0])})")
        else:
            cat_choice = get_user_choice("Select functional category", cat_options, cat_default)
            named = _TYPED_FUNCTIONAL.get("hit")          # typed at the family prompt
        if keep_key and cat_choice == keep_key:
            options["dft_functional"] = options["functional"]
            return options
        
        category = ordered_categories[int(cat_choice) - 1]
        functionals = FUNCTIONAL_CATEGORIES[category]["functionals"]
        
        # Select specific functional
        if not named:
            print(f"\nAvailable {_group_name(category)}:")
        func_options = []
        default_func = None
        
        # Try to find current functional in this category
        base_functional = current_functional.replace("-D3", "").replace("-D4", "") if current_functional else ""

        # The default: the current functional when it is in this category, else the category's own
        # (CATEGORY_DEFAULT: PBE for GGA, HSE06 for the hybrids, ...), else the first
        for i, func in enumerate(functionals, 1):
            if func == base_functional:
                default_func = str(i)
        if default_func is None and CATEGORY_DEFAULT.get(category) in functionals:
            default_func = str(functionals.index(CATEGORY_DEFAULT[category]) + 1)
        if not default_func:
            default_func = "1"

        for i, func in enumerate(functionals, 1):
            desc = FUNCTIONAL_CATEGORIES[category]["descriptions"].get(func, "")
            # Check if functional supports D3
            d3_marker = " [D3✓]" if func in D3_FUNCTIONALS else ""
            full_desc = f"{func} - {desc}{d3_marker}" + (" (default)" if str(i) == default_func else "")
            if not named:
                print(f"{i}: {full_desc}")
            func_options.append((str(i), func))

        # The parent's dispersion state is the default: a blank answer keeps
        # it. Defaulting to "yes" turned PBE0/HSE06/HSEsol/... parents into
        # their -D3 versions on every planless or blank-answer run.
        parent_d3 = (not from_parent or bool(options.get("dispersion"))
                     or current_functional.upper().endswith("-D3"))

        while True:
            if named:
                func_choice, named = str(named[1]), None       # asked for once: a second pass (D3 refused) asks
            else:
                func_choice = get_user_choice(f"Select {FUNCTIONAL_CATEGORIES[category]['name'].split()[0]} functional", func_options, default_func)
            chosen = functionals[int(func_choice) - 1]
            use_d3 = None
            # Ask about D3 dispersion if functional supports it
            if chosen in D3_FUNCTIONALS:
                use_d3 = yes_no_prompt(f"\nAdd D3 dispersion correction to {chosen}?",
                                       "yes" if parent_d3 else "no")
            if use_d3 or _written_functional_is_valid(chosen, False):
                break
            # B97: CRYSTAL23 has it only as B97-D3 (and B97H, B973C); it
            # rejects a bare B97 and B97 is not an EXCHANGE choice.
            print(f"{chosen} is available in CRYSTAL23 only with D3 ({chosen}-D3); "
                  f"choose it with D3, or another functional.")

        options["functional"] = chosen
        options["dft_functional"] = options["functional"]  # Added for compatibility

        if use_d3 is not None:
            if use_d3:
                options["dispersion"] = True
                options["use_dispersion"] = True  # Added for compatibility
                options["functional"] += "-D3"
            else:
                options["dispersion"] = False
                options["use_dispersion"] = False
        elif chosen == base_functional and current_functional.upper().endswith("-D3"):
            # The parent's own "<name>-D3" keyword for a functional outside
            # D3_FUNCTIONALS that CRYSTAL23 accepts (wB97X-D3): nothing to
            # ask, keep it. The ones it rejects were sent to the replacement
            # prompt above.
            options["functional"] = current_functional
            options["dispersion"] = True
            options["use_dispersion"] = True
        elif chosen != base_functional:
            # A different functional with no D3 option: nothing to carry over.
            options["dispersion"] = False
            options["use_dispersion"] = False
    
    return options


def get_shared_calculation_options() -> Dict[str, Any]:
    """Get calculation options for shared settings mode"""
    options = {}
    
    # Symmetry configuration first
    symmetry_config = configure_symmetry_handling()
    options.update(symmetry_config)
    
    # Calculation type
    options["calculation_type"] = get_calculation_type()
    
    # Calculation-specific settings immediately after type selection
    if options["calculation_type"] == "OPT":
        options["optimization_settings"] = configure_optimization()
    elif options["calculation_type"] == "FREQ":
        freq_settings = get_frequency_configuration()
        options["frequency_settings"] = freq_settings
        if freq_settings.get("use_advanced"):
            options["advanced_freq_settings"] = get_advanced_frequency_settings()
    
    # Method configuration
    options = configure_method(options, from_parent=False)
    
    # Basis set
    basis_config = select_basis_set_with_defaults(
        [], 
        options.get("method_type", "DFT"), 
        options.get("functional"),
        current_basis_type=options.get("basis_set_type", "INTERNAL"),
        current_basis=options.get("basis_set", "POB-TZVP-REV2")
    )
    options.update(basis_config)
    
    # DFT grid (right after functional and basis set for DFT calculations)
    if options["method_type"] == "DFT":
        options["dft_grid"] = configure_dft_grid(options.get("functional", ""))
    
    # Tolerances
    options["tolerances"] = configure_tolerances(calculation_type=options.get("calculation_type"))
    
    # Advanced electronic and convergence settings
    advanced_config = configure_advanced_electronic_settings(options)
    options.update(advanced_config)
    
    return options


def get_calculation_options_from_current(current_settings: Dict[str, Any], 
                                        shared_mode: bool = False,
                                        calc_type: str = None, guessp_f9: str = None) -> Dict[str, Any]:
    """Get calculation options starting from current settings
    
    Args:
        current_settings: Current settings extracted from files
        shared_mode: If True, only ask for calculation settings to be shared
        calc_type: Pre-selected calculation type (bypasses selection menu)
        
    Returns:
        dict: Options for the calculation
    """
    options = current_settings.copy()
    # The source calculation's own type (the deck parser's reading), before
    # the new calculation's type replaces it below.
    parent_calc_type = current_settings.get("calculation_type")
    
    # Determine if we're in expert mode (when calc_type is pre-selected)
    expert_mode = calc_type is not None
    # Without --calc-type the type is asked first, so "Use these exact settings" keeps the settings for the
    # type chosen (answering y wrote another deck of the parent's type without a question)
    asked_type = None

    if not shared_mode:
        # Display current settings (one heading: display_current_settings's own)
        display_current_settings(current_settings, extracted=True, expert_mode=expert_mode)
        old_first = None
        if calc_type is None:
            # A script written for MACE 1.1.6 answers "Use these exact settings?" first: with no terminal its y or
            # n here is read as 1.1.6 read it, so its later answers stay on the questions they were written for
            asked_type = get_calculation_type(from_parent=True, piped_old=OLD_FIRST_ANSWERS)
            if asked_type in (KEEP_116, MODIFY_116):
                old_first, asked_type = asked_type, None

        if old_first is KEEP_116:
            _say_old_first(old_first, parent_calc_type)
            keep_settings = True
        elif old_first is MODIFY_116:
            _say_old_first(old_first, parent_calc_type)
            keep_settings = False
            asked_type = get_calculation_type(from_parent=True)
        else:
            # Ask if user wants to keep current settings
            print("\nYou can either:")
            print("  - Use these exact settings for the new calculation")
            print("  - Modify settings (change functional, basis set, tolerances, etc.)")
            keep_settings = yes_no_prompt(
                "\nUse these exact settings for the new calculation?", "no"
            )
    else:
        keep_settings = False
    
    if not keep_settings or shared_mode:
        # In shared mode, first show current settings
        if shared_mode:
            display_current_settings(current_settings, extracted=True, expert_mode=expert_mode)
            use_extracted = yes_no_prompt(
                "\nUse these extracted settings as baseline for shared configuration?", "yes"
            )
            if not use_extracted:
                # Reset to defaults if user doesn't want extracted settings
                options = {
                    # Start with sensible defaults
                    "method": "DFT",
                    "method_type": "DFT", 
                    "functional": "HSE06-D3",
                    "basis_set": "POB-TZVP-REV2",
                    "basis_set_type": "INTERNAL",
                    "dft_grid": "XLGRID",
                    "spin_polarized": True,
                    "is_spin_polarized": True,
                    "tolerances": scf_tolerances("1"),
                    "scf_settings": {
                        "method": "DIIS",
                        "maxcycle": 800,
                        "fmixing": 30,
                        "ppan": True,
                        "biposize": 110000000,
                        "exchsize": 110000000
                    }
                }
                
                # First configure symmetry when starting fresh
                print("\nConfiguring symmetry settings...")
                symmetry_config = configure_symmetry_handling(from_crystal_output=True)
                options.update(symmetry_config)
        else:
            # Using extracted settings, keep existing symmetry
            for key in ["spacegroup", "origin_setting", "dimensionality", "write_only_unique"]:
                if key in current_settings:
                    options[key] = current_settings[key]
        
        # Get calculation type (use pre-selected if provided)
        if calc_type:
            options["calculation_type"] = calc_type
            print(f"\n  Calculation type: {calc_type} (pre-selected)")
        elif asked_type:
            options["calculation_type"] = asked_type
        else:
            options["calculation_type"] = get_calculation_type(from_parent=True)
        
        # Calculation-specific settings - do this IMMEDIATELY after calc type selection
        print("\n" + "="*60)
        print(f"CALCULATION-SPECIFIC SETTINGS: {options['calculation_type']}")
        print("="*60)
        
        if options["calculation_type"] == "SP":
            # Single point calculations - remove redundant prompt
            # The user already selected SP, no need to ask if they want to configure it
            pass  # SP configuration happens with tolerances below
        elif options["calculation_type"] == "OPT":
            parent_opt = dict(options.get("optimization_settings") or {})
            current_opt_type = (options.get("optimization_type")
                                or parent_opt.get("type") or "FULLOPTG")
            current_opt_desc = describe_opt_type(current_opt_type)
            if not shared_mode or yes_no_prompt(f"\nChange optimization settings? (Current: {current_opt_desc})", "no"):
                # The parent's OPTGEOM supplies the defaults, so blank answers
                # keep its type, tolerances, MAXCYCLE and MAXTRADIUS.
                if parent_opt:
                    parent_opt.setdefault("type", current_opt_type)
                opt_settings = configure_optimization(
                    parent_opt, dimensionality=options.get("dimensionality", current_settings.get("dimensionality")))
                options["optimization_type"] = opt_settings.get("type", "FULLOPTG")
                options["optimization_settings"] = opt_settings
        elif options["calculation_type"] == "FREQ":
            # Check if there are existing freq settings
            current_freq_mode = "Not configured"
            if "freq_settings" in options and options["freq_settings"]:
                freq_mode = options["freq_settings"].get("freq_mode", "FREQCALC")
                if freq_mode == "ANHARM":
                    current_freq_mode = "ANHARM - Anharmonic X-H stretching"
                else:
                    # Check for template or custom settings
                    if options["freq_settings"].get("template"):
                        template_name = options["freq_settings"]["template"]
                        current_freq_mode = f"FREQCALC - {template_name} template"
                    else:
                        current_freq_mode = "FREQCALC - Harmonic frequencies"
            
            # Always configure frequency settings for FREQ calculations
            from .d12_calc_freq import get_frequency_configuration
            freq_settings = get_frequency_configuration(current_settings=options, shared_mode=shared_mode)
            options["freq_settings"] = freq_settings
            if not shared_mode:
                # Refuse a dispersion this system cannot take now, not after
                # the method, basis and SCF questions (a batch's files are
                # checked one by one when their decks are written).
                from .d12_calc_freq import phonon_dispersion_refusal, PhononDispersionRefused, gamma_only_phonon_dos
                freq_settings = gamma_only_phonon_dos(options.get("dimensionality", "CRYSTAL"), freq_settings)
                options["freq_settings"] = freq_settings
                refusal = phonon_dispersion_refusal(
                    options.get("dimensionality", "CRYSTAL"), freq_settings, None)
                if refusal:
                    raise PhononDispersionRefused(refusal)
        # a chain whose parent ran in a rod group: its frequency deck's group (rod group 1 by default)
        group = options.get("spacegroup")
        if (options["calculation_type"] in ("FREQ", "QHA") and options.get("dimensionality") == "POLYMER"
                and isinstance(group, int) and not isinstance(group, bool) and group > 1):
            options.update(ask_freq_rod_group())

        # Ensure method_type is set from functional if not already present
        if "method_type" not in options and "functional" in options:
            functional = options.get("functional", "")
            if functional and (functional in ["RHF", "UHF", "HF3C", "HFSOL3C"] or functional.startswith("HF")):
                options["method_type"] = "HF"
            else:
                options["method_type"] = "DFT"
        
        # Method configuration. A parent functional MACE could not identify
        # is always asked about, shared mode included.
        current_functional = options.get("functional", "Not set")
        current_method = options.get("method_type", "DFT")
        if (not shared_mode or _functional_unknown(options)
                or yes_no_prompt(f"\nChange method/functional? (Current: {current_method}/{current_functional})", "no")):
            options = configure_method(options)
        # A functional changed to a meta-GGA: the parent's grid was chosen for
        # the old functional, so the default becomes CRYSTAL's own grid for the
        # new one (no grid keyword; B15). A grid chosen below still wins.
        # One rule with the config path (d12_constants.followup_grid).
        new_functional = options.get("functional")
        grid = followup_grid(current_functional, new_functional, False)
        if options.get("method_type", "DFT") == "DFT" and grid is not None:
            options["dft_grid"] = grid
        
        # Basis set - use 'or' to handle both missing key and None value
        current_basis = options.get("basis_set") or "Not set"
        current_basis_type = options.get("basis_set_type") or "INTERNAL"
        has_original_external = options.get("has_original_external_basis", False)

        # Show special message if we have original external basis from D12
        if has_original_external and "from original D12" in str(current_basis):
            print(f"\nNote: Original external basis set data is available from the D12 file.")
            print(f"      Keeping the current basis will reuse this data.")

        # The parent's own EXTERNAL basis records are the default. Going
        # straight to the library menu replaced them with the library file's
        # basis (different exponents) on every blank-answer or planless run.
        # A functional that dictates its basis (the 3c methods) still goes
        # through the selection, which assigns the required basis.
        keep_original_external = False
        if (not shared_mode and has_original_external
                and options.get("use_original_external_basis")
                and current_basis_type == "EXTERNAL"
                and not _required_basis_for(options.get("functional"))):
            keep_original_external = yes_no_prompt(
                "\nKeep the basis set from the original D12?", "yes")

        if keep_original_external:
            pass
        elif not shared_mode or yes_no_prompt(f"\nChange basis set? (Current: {current_basis} [{current_basis_type}])", "no"):
            basis_config = select_basis_set_with_defaults(
                [],
                options.get("method_type", "DFT"),
                options.get("functional"),
                current_basis_type=current_basis_type,
                current_basis=current_basis
            )
            options.update(basis_config)
            # Clear the original external basis flag if user is changing the basis
            options["use_original_external_basis"] = False
        
        # DFT grid (right after functional and basis set for DFT calculations)
        if options.get("method_type", "DFT") == "DFT":
            # A switch to HSEsol-3c gets its XLGRID (the config route's rule;
            # the parent's grid was chosen for another functional), so the
            # shared question names XLGRID as the current grid
            if (shared_mode and str(options.get("functional") or "").upper() == "HSESOL3C"
                    and str(current_functional or "").upper() != "HSESOL3C"):
                options["dft_grid"] = "XLGRID"
            current_grid = options.get("dft_grid", "XLGRID")
            if not shared_mode or yes_no_prompt(f"\nChange DFT grid? (Current: {current_grid})", "no"):
                options["dft_grid"] = configure_dft_grid_with_defaults(
                    options.get("functional", ""), 
                    current_grid=current_grid,
                    parent_functional=current_functional
                )
            else:
                # the grid kept by "no" warns as a chosen one does (an
                # HSEsol-3c parent's grid coarser than XLGRID)
                warning = grid_warning(options.get("functional"), options.get("dft_grid"))
                if warning:
                    print(f"Warning: {warning}")
        
        # Tolerances - handle SP, OPT, and FREQ calculations with nice formatting
        if options["calculation_type"] in ["SP", "OPT", "FREQ"]:
            # For SP and OPT, give special tolerance options with convergence choices
            print("\n" + "="*60)
            if options["calculation_type"] == "SP":
                print("SCF CONVERGENCE SETTINGS FOR SP CALCULATION")
            elif options["calculation_type"] == "OPT":
                print("SCF CONVERGENCE SETTINGS FOR OPT CALCULATION")
            else:  # FREQ
                print("SCF CONVERGENCE SETTINGS FOR FREQ CALCULATION")
            print("="*60)
            
            print("\nSCF convergence tolerances control the electronic structure accuracy:")
            print("  TOLINTEG: Integral accuracy thresholds")
            print("  TOLDEE: Energy convergence threshold")
            
            print("\nChoose SCF convergence level:")
            
            if options["calculation_type"] == "FREQ":
                # For FREQ, default should be Very Tight (9s)
                print(f"1. Standard - {describe_scf_preset('1')}")
                print("   Basic convergence (not recommended for frequencies)")
                
                print(f"\n2. Tight - {describe_scf_preset('2')}")
                print("   Good convergence for preliminary frequency calculations")
                
                print(f"\n3. Very tight - {describe_scf_preset('3')}")
                print("   Recommended for accurate frequencies and force constants")
                
                print("\n4. Custom - Set your own tolerances")
                
                # Very tight by default, or the parent's values where they are
                # tighter (freq_default_tolerances: never looser than the
                # parent). A FREQ parent chose its tolerances for FREQ: its own
                # level is the default then.
                freq_tol = freq_default_tolerances(parent_calc_type, options.get("tolerances"))
                default_choice = _tolerance_preset_for(freq_tol, "FREQ")
                if (default_choice == "keep" and describe_scf_values(freq_tol)
                        != describe_scf_values(options.get("tolerances") or {})):
                    default_choice = "tighter"
            else:
                # SP and OPT calculations; Loose is level 0, so the other
                # levels keep their numbers
                print(f"0. Loose - {describe_scf_preset('0', options['calculation_type'])}")
                print("   CRYSTAL23's own defaults: faster, for screening and pre-optimization")
                print(f"1. Standard - {describe_scf_preset('1')}")
                if options["calculation_type"] == "SP":
                    print("   Good for most single point calculations")
                else:
                    print("   Good for most geometry optimizations")
                
                print(f"\n2. Tight - {describe_scf_preset('2')}")
                if options["calculation_type"] == "SP":
                    print("   Recommended for accurate energies and properties")
                else:
                    print("   Recommended for accurate forces and final optimizations")
                
                print(f"\n3. Very tight - {describe_scf_preset('3')}")
                print("   High precision for benchmarking or difficult cases")
                
                print("\n4. Custom - Set your own tolerances")
                
                # Default to the parent's own level, so pressing Enter keeps it.
                default_choice = _tolerance_preset_for(options.get("tolerances"), options["calculation_type"])

            # Parent tolerances that match no preset are a choice of their
            # own, after Custom (the preset numbers stay the same), and the
            # default wherever the parent's level would be.
            keep_key = None
            if _tolerance_preset_for(options.get("tolerances"), options["calculation_type"]) == "keep":
                keep_key = "5"
                print(f"\n{keep_key}. {KEEP_PARENT_OPTION} - {describe_scf_values(options['tolerances'])}")
                print("   The parent's own TOLINTEG and TOLDEE, unchanged")
                if default_choice == "keep":
                    default_choice = keep_key
            # FREQ on a parent tighter than Very tight in some values only:
            # each value the larger of the two, as its own choice.
            tighter_key = None
            if default_choice == "tighter":
                tighter_key = "6" if keep_key else "5"
                print(f"\n{tighter_key}. {FREQ_TIGHTER_OPTION} - {describe_scf_values(freq_tol)}")
                print("   Each value the larger of the parent's and Very tight's: none looser than the parent's")
                default_choice = tighter_key
            last = tighter_key or keep_key or "4"
            first = "1" if options["calculation_type"] == "FREQ" else "0"
            prompt = f"\nSelect SCF convergence level [{first}-{last}, default={default_choice}]: "
            convergence_choice = input(prompt).strip() or default_choice
            invalid = 0
            while first == "1" and convergence_choice == "0":
                # FREQ offers no Loose: never below Very tight or the parent
                invalid = freq_loose_rejected(invalid, prompt, last)
                print(f"Loose (0) is not offered for frequency calculations; choose 1-{last}.")
                try:
                    convergence_choice = input(prompt).strip() or default_choice
                except EOFError:
                    freq_answers_ended(invalid, prompt, last)
                    raise

            if keep_key and convergence_choice in (keep_key, "keep"):
                # Leave options["tolerances"] as parsed from the parent.
                print("Keeping the current SCF convergence settings")
            elif tighter_key and convergence_choice == tighter_key:
                options["tolerances"] = dict(freq_tol)
                print(f"Using {describe_scf_values(freq_tol)}")
            elif convergence_choice in scf_levels(options["calculation_type"]):
                options["tolerances"] = scf_tolerances(convergence_choice, options["calculation_type"])
                if options["calculation_type"] == "SP" and convergence_choice not in ("0", "1"):
                    options["use_tight_sp"] = True
                name = SCF_TOLERANCE_PRESETS[convergence_choice]["name"].lower()
                print(f"Using {name} SCF convergence")
            else:
                # Custom tolerances: the menu's default level and values are
                # the parent's (FREQ: freq_default_tolerances, Very tight or
                # tighter).
                current_tol = options.get("tolerances")
                if options["calculation_type"] == "FREQ":
                    current_tol = freq_default_tolerances(parent_calc_type, current_tol)
                options["tolerances"] = configure_tolerances(calculation_type=options["calculation_type"],
                                                             current=current_tol)
                # a TOLDEE typed other than the one offered is written as given, also below a module's
                # floor (decision 58, with its warning)
                if str((options["tolerances"] or {}).get("TOLDEE")) != str((current_tol or {}).get("TOLDEE")):
                    options["toldee_explicit"] = True
        else:
            # This else block should not be reached anymore since we handle FREQ above
            # But keep it for any future calculation types
            current_tol = options.get("tolerances", {})
            tol_info = f"TOLDEE={current_tol.get('toldee', 7)}"
            if current_tol.get("tolinteg"):
                tol_info = f"TOLINTEG={' '.join(map(str, current_tol['tolinteg']))}, {tol_info}"
            if not shared_mode or yes_no_prompt(f"\nChange tolerances? (Current: {tol_info})", "no"):
                options["tolerances"] = configure_tolerances(calculation_type=options.get("calculation_type"))
        
        # Advanced electronic and convergence settings
        # Show current advanced settings with (Default) markers where appropriate
        print("\n" + "="*60)
        print("CURRENT ADVANCED ELECTRONIC AND CONVERGENCE SETTINGS")
        print("="*60)
        
        # Check if we have actual settings or defaults
        has_spin_setting = "spin_polarized" in options or "is_spin_polarized" in options
        current_spin = "Yes" if options.get("spin_polarized", options.get("is_spin_polarized", True)) else "No"
        
        has_spinlock = "spinlock" in options
        current_spinlock = options.get("spinlock", 0)
        
        has_smearing = "use_smearing" in options or "smearing" in options
        current_smearing = "Yes" if options.get("use_smearing", False) else "No"
        
        # Get SCF settings or use defaults
        current_scf = options.get("scf_settings", {})
        has_scf = bool(current_scf)  # Check if we have any SCF settings
        
        # Extract individual SCF values with defaults
        current_scf_method = current_scf.get("method", "DIIS")
        current_maxcycle = current_scf.get("maxcycle", 800)
        current_fmixing = current_scf.get("fmixing", 30)
        current_ppan = "Yes" if current_scf.get("ppan", ppan_default(options)) else "No"
        current_biposize = current_scf.get("biposize", 110000000)
        current_exchsize = current_scf.get("exchsize", 110000000)
        
        # Check for LEVSHIFT
        has_levshift = "levshift" in options
        levshift_info = "None"
        if has_levshift and options["levshift"]:
            levshift_info = f"{options['levshift']['shift']} Hartree for {options['levshift']['ncycles']} cycles"
        elif _parent_levshift(options):
            has_levshift = True
            levshift_info = "{} {} (ISHIFT ILOCK)".format(*_parent_levshift(options))
        
        # Display with (Default) markers
        print(f"Spin polarization: {current_spin}{'' if has_spin_setting else ' (Default)'}")
        if current_spin == "Yes":
            spinlock_desc = '(automatic spin optimization)' if current_spinlock == 0 else ''
            print(f"SPINLOCK: {current_spinlock} {spinlock_desc}{'' if has_spinlock else ' (Default)'}")
        print(f"Fermi smearing: {current_smearing}{'' if has_smearing else ' (Default)'}")
        print(f"LEVSHIFT: {levshift_info}{'' if has_levshift else ' (Default)'}")
        print(f"SCF method: {current_scf_method}{'' if current_scf.get('method') else ' (Default)'}")
        print(f"SCF max cycles: {current_maxcycle}{'' if current_scf.get('maxcycle') else ' (Default)'}")
        print(f"FMIXING: {current_fmixing}%{'' if current_scf.get('fmixing') else ' (Default)'}")
        # a parsed parent deck's PPAN (mulliken_analysis, CRYSTALOptToD12.keep_parent_ppan) is the parent's value
        ppan_from = '' if current_scf.get('ppan') is not None else \
            ' · from the parent' if 'mulliken_analysis' in options else ' (Default)'
        print(f"PPAN: {current_ppan} (Mulliken population analysis){ppan_from}")
        
        # Check if BIPOSIZE/EXCHSIZE were explicitly set
        has_bipo_exch = current_scf.get('biposize') is not None or current_scf.get('exchsize') is not None
        print(f"BIPOSIZE/EXCHSIZE: {current_biposize}/{current_exchsize}{'' if has_bipo_exch else ' (Default)'}")
        print("="*60)
        
        if not shared_mode or yes_no_prompt(f"\nChange advanced electronic and convergence settings?", "no"):
            # User wants to change settings - go directly into configuration mode
            # Don't ask again "Use these current settings?" since they just said they want to change
            advanced_config = configure_advanced_electronic_settings(options, force_configure=True)
            options.update(advanced_config)
            # GUESSP (manual pp. 114-115): offered when the parent left a density matrix
            # (guessp_f9, from CRYSTALOptToD12) and the spin treatment stays the parent's
            from .d12_constants import spin_state_change
            if guessp_f9 and not spin_state_change(current_settings, options) and yes_no_prompt(
                    "\nRestart from parent density (GUESSP)?", "no"):
                options["guessp_restart"] = True
        else:
            # Keep existing settings if not changing
            pass

    if keep_settings and not shared_mode and (calc_type or asked_type):
        # "Use these exact settings" keeps the parent's settings, but not its
        # calculation type when --calc-type (or the type question) asks for
        # another: an OPT parent with --calc-type FREQ was written as an OPT deck.
        calc_type = calc_type or asked_type
        options["calculation_type"] = calc_type
        if calc_type == "FREQ":
            options["tolerances"] = freq_default_tolerances(
                parent_calc_type, current_settings.get("tolerances"))

    # "Use these exact settings" never reached the method questions: an
    # unidentified parent functional falls back to HSE06, with a warning.
    ensure_known_functional(options)
    return options


def get_calculation_options(current_settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Get complete calculation options interactively (wrapper for compatibility).
    
    Args:
        current_settings: Optional current settings (not used for new configurations)
        
    Returns:
        Dictionary with all calculation settings
    """
    # For compatibility, just call get_calculation_options_new
    return get_calculation_options_new()


def _shown_method(settings: Dict[str, Any]) -> Dict[str, Any]:
    """The method and basis set keys the menus read their defaults from (configure_method's
    ``method_type`` and ``functional``, the dispersion as a "-D3" name; the basis set) for a
    caller's ``settings`` (cif2d12 options)."""
    out = {k: settings[k] for k in ("basis_set", "basis_set_type") if settings.get(k)}
    if str(settings.get("method") or settings.get("method_type") or "").upper() == "HF":
        out.update(method="HF", method_type="HF", functional=settings.get("hf_method") or "")
        return out
    name = str(settings.get("dft_functional") or settings.get("functional") or "")
    d3 = bool(settings.get("use_dispersion") or settings.get("dispersion"))
    if d3 and not name.upper().endswith("-D3"):
        name += "-D3"
    out.update(method="DFT", method_type="DFT", functional=name, dispersion=d3)
    return out


def get_calculation_options_new(deck_group: Optional[Callable[[Dict[str, Any]], Any]] = None,
                                fixed_atoms_check: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
                                taken: Optional[Dict[str, Any]] = None, detected: Optional[List[str]] = None,
                                fixed: Optional[Dict[str, Any]] = None,
                                magnetic: Optional[Callable[..., None]] = None) -> Dict[str, Any]:
    """Get calculation options for new calculations (from CIF)

    ``deck_group`` (mace convert with one structure, NewCifToD12.deck_k_group): the options so far ->
    the group the deck is written in, so a typed k-point mesh CRYSTAL would stop on is refused at
    the question (each deck is checked again at write time). ``fixed_atoms_check`` (the same,
    NewCifToD12.deck_fixed_atoms_refusal): the options so far -> why fixed atoms cannot be written
    for that deck, said instead of the question, or None. ``taken`` (a dict, mace convert): gets
    ``custom`` True when the user answers no to the default settings. ``detected`` (mace convert):
    the kind each CIF of the folder detects as (NewCifToD12.detected_kinds); nothing is detected here.
    It gives the screen's line, the question's default (the folder's one kind; for a folder of
    several kinds a fifth entry, "Detect per file", which leaves the key out) and, while the key is
    out, the rows a kind decides. Without it the default is 3D, as in 1.1.6. ``fixed``: values given
    otherwise, whose questions are not asked: ``dimensionality`` (--dimensionality; a structure's own),
    ``calculation_type``, ``symmetry_handling`` (the whole symmetry block), ``low_dim_symmetry``,
    ``point_group``, ``rod_group``, ``freq_rod_group`` (their flags); and ``settings``: the options a
    caller writes when nothing is changed (mace next's hand-off from another code's run), shown in
    place of the preset, taken whole by Enter and the method and basis set menus' defaults.
    ``magnetic`` (mace convert): the Magnetic order question (MAG-SPEC 6.2), asked after the default
    settings are taken, or after the spin question answered yes."""
    options = {}
    # a project folder's functional and basis set (mace-folder.toml [setup]): no parent here
    scratch = scratch_defaults()
    fixed = fixed or {}
    given = fixed.get("dimensionality")
    shown = fixed.get("settings")

    # First, show default settings and ask if user wants to use them
    if shown is None:
        display_default_settings(scratch, detected, given)
    else:
        display_current_settings(dict(shown, functional=shown.get("hf_method") or shown.get("dft_functional")))
    use_defaults = yes_no_prompt("\nDo you want to use these default settings?", "yes")
    if taken is not None:
        taken["custom"] = not use_defaults
    if use_defaults and magnetic is not None:
        magnetic()

    if use_defaults and shown is not None:
        options = json.loads(json.dumps(shown))     # what the caller writes, as it is
    elif use_defaults:
        # Use all default settings
        options = DEFAULT_SETTINGS.copy()
        if "functional" in scratch:
            base, d3, _src = scratch["functional"]
            d3 = (base in D3_FUNCTIONALS) if d3 is None else d3
            options["functional"] = options["dft_functional"] = base
            options["dispersion"] = d3
            options["dft_grid"] = default_grid_for(base)
        if "basis_set" in scratch:
            options["basis_set"] = scratch["basis_set"][0]
        options["optimization_settings"] = DEFAULT_OPT_SETTINGS.copy()
        options["tolerances"] = DEFAULT_TOLERANCES.copy()
        options["calculation_type"] = "OPT"  # Default to optimization
        options["optimization_type"] = "FULLOPTG"  # Default optimization type
        # The dimensionality: the given one, else each CIF's detected one (no key: never saved), else 3D (a
        # caller that reads no CIF)
        if given or detected is None:
            options["dimensionality"] = given or "CRYSTAL"
        else:
            options.pop("dimensionality", None)

        # Add default symmetry settings
        options["symmetry_handling"] = "CIF"
        options["write_full_cell"] = False
        options["validate_symmetry"] = True
        options["trigonal_axes"] = "AUTO"
        options["origin_choice"] = "AUTO"
        
        # Set additional compatibility keys
        options["method"] = "DFT"
        options["method_type"] = "DFT"
        options["dft_functional"] = options.get("functional", "HSE06")
        options["use_dispersion"] = options.get("dispersion", True)
        options["is_spin_polarized"] = options.get("spin_polarized", True)
        options["scf_method"] = "DIIS"
        options["scf_maxcycle"] = 800
        options["fmixing"] = 30
        
        # Set frequency settings if needed
        options["freq_settings"] = DEFAULT_FREQ_SETTINGS.copy()
        
        # Smearing is off by default
        options["smearing"] = None
        options["use_smearing"] = False
        options["smearing_width"] = 0.0

    if use_defaults:
        # IMPORTANT: Even with defaults, always prompt for basis set selection
        # This ensures users can choose between internal/external basis sets
        print("\n" + "="*60)
        print("BASIS SET SELECTION")
        print("="*60)
        print("Even with default settings, you can choose your preferred basis set type.")
        
        # Get basis set selection with current defaults as fallbacks
        basis_config = select_basis_set_with_defaults(
            [], 
            options.get("method_type", "DFT"), 
            options.get("functional"),
            current_basis_type=options.get("basis_set_type", "INTERNAL"),
            current_basis=options.get("basis_set", "POB-TZVP-REV2")
        )
        options.update(basis_config)
    else:
        # Custom settings - go through each option in the correct order
        
        # 1. Symmetry configuration FIRST (a caller's symmetry handling: the whole block is its)
        if "symmetry_handling" in fixed:
            options["symmetry_handling"] = fixed["symmetry_handling"]
        else:
            symmetry_config = configure_symmetry_handling()
            options.update(symmetry_config)
        
        # 2. Dimensionality selection (affects available calculations): the folder's one detected kind is the
        # default; a folder of several kinds gets "Detect per file" as entry 5 and its default. The entries keep
        # their words: GUI Setup answers this question by them (answer_driver.pick)
        kinds = list(detected or [])
        one = kinds[0] if kinds and len(set(kinds)) == 1 else None
        dimensionality_options = [(str(i), DIMENSIONALITY_SHOWN[kind])
                                  for i, kind in enumerate(DIMENSIONALITY_KINDS, 1)]
        if len(set(kinds)) > 1:
            dimensionality_options.append(("5", "Detect per file"))
        
        dimensionality_map = {
            "1": "CRYSTAL",
            "2": "SLAB",
            "3": "POLYMER",
            "4": "MOLECULE"
        }
        
        if given:
            options["dimensionality"] = given
        else:
            print("\nSelect system dimensionality:")
            for key, desc in dimensionality_options:
                print(f"{key}. {desc}")

            default = "5" if len(set(kinds)) > 1 else str(DIMENSIONALITY_KINDS.index(one) + 1) if one else "1"
            dim_choice = get_user_choice("Select system dimensionality", dimensionality_options, default)
            if dim_choice in dimensionality_map:
                options["dimensionality"] = dimensionality_map[dim_choice]
        # the kinds the rows below are asked for: the one chosen, or with "Detect per file" each file's
        dim = options.get("dimensionality")
        kinds = {dim} if dim else set(kinds)

        # 2a. A molecule: the point group its deck is written in
        # 2b. A chain: the rod group its deck is written in
        # (one answer serves both: with molecules and chains among the files each keeps its own default)
        low_dim = {k: fixed[k] for k in ("low_dim_symmetry", "point_group", "rod_group") if k in fixed}
        if low_dim:
            options.update(low_dim)
        elif "MOLECULE" in kinds and "POLYMER" not in kinds:
            options.update(ask_molecule_symmetry())
        elif "POLYMER" in kinds and "MOLECULE" not in kinds:
            options.update(ask_chain_symmetry())

        # 3. Calculation type
        options["calculation_type"] = fixed.get("calculation_type") or get_calculation_type()
        
        # 3a. Immediately configure OPT/FREQ settings if needed
        if options["calculation_type"] == "OPT":
            # Get optimization configuration right after selecting OPT
            # (with each file's kind: a 3D-only row, the target pressure, is asked only when every file is 3D)
            opt_config = configure_optimization(
                dimensionality=dim or next(k for k in DIMENSIONALITY_KINDS[1:] if k in kinds),
                fixed_atoms_why=fixed_atoms_check(options) if fixed_atoms_check else None)
            # Store both the optimization type and settings properly
            options["optimization_type"] = opt_config.get("type", "FULLOPTG")
            options["optimization_settings"] = opt_config
        elif options["calculation_type"] == "FREQ":
            freq_settings = get_frequency_configuration()
            options["frequency_settings"] = freq_settings
            if freq_settings.get("use_advanced"):
                options["advanced_freq_settings"] = get_advanced_frequency_settings()
            # a chain asked in its rod group: the frequency deck's group (rod group 1 by default)
            if "freq_rod_group" in fixed:
                options["freq_rod_group"] = fixed["freq_rod_group"]
            elif "POLYMER" in kinds and (
                    options.get("low_dim_symmetry") == "AUTO" or (options.get("rod_group") or 1) > 1):
                options.update(ask_freq_rod_group())

        # 4. Method selection (HF/DFT); a project folder's functional is the menus' default, a caller's
        # settings' method and basis set before it (the current functional first, its D3 as it is)
        if shown is not None:
            options.update(_shown_method(shown))
        elif "functional" in scratch:
            base, d3, _src = scratch["functional"]
            options["functional"] = base + ("-D3" if d3 else "")
        options = configure_method(options, from_parent=shown is not None)
        
        # 5. Functional selection (if DFT) - already handled in configure_method
        
        # 6. Basis set selection
        basis_config = select_basis_set_with_defaults(
            [], 
            options.get("method_type", "DFT"), 
            options.get("functional"),
            current_basis_type=options.get("basis_set_type", "INTERNAL"),
            current_basis=options.get("basis_set", scratch["basis_set"][0] if "basis_set" in scratch else "POB-TZVP-REV2")
        )
        options.update(basis_config)
        
        # 7. DFT grid (right after functional and basis set for DFT calculations)
        if options["method_type"] == "DFT":
            options["dft_grid"] = configure_dft_grid(options.get("functional", ""))
        
        # 8. Tolerance settings (basic tolerances)
        options["tolerances"] = configure_tolerances(calculation_type=options.get("calculation_type"))

        # 8a. The k-point mesh (SHRINK), periodic systems only: Enter keeps MACE's mesh from the
        # cell (no key, the deck written before); a mesh is opt2d12's k_points_for_all_files
        if kinds != {"MOLECULE"}:
            from .d12_constants import ask_k_mesh, typed_k_mesh, AUTO_K_POINTS
            refusal = None
            if deck_group is not None and dim:
                def refusal(typed):
                    group = deck_group(options)
                    return None if group is None else typed_k_mesh(typed, dim, group)[2]
            mesh = ask_k_mesh(refusal)
            if mesh != AUTO_K_POINTS:
                options["k_points_for_all_files"] = mesh

        # 9. Advanced electronic and convergence settings
        advanced_config = configure_advanced_electronic_settings(options, magnetic=magnetic)
        options.update(advanced_config)
    
    return options


def ask_molecule_symmetry() -> Dict[str, Any]:
    """The symmetry of a MOLECULE deck written from a structure file: ``low_dim_symmetry`` (AUTO, the
    default: the point group MACE finds; NONE: every atom, point group 1), or a named ``point_group``."""
    from mace.utils.lowdim_groups import LOW_DIM_SYMMETRY_DEFAULT
    symmetry_options = [
        ("1", "AUTO - Use the point group MACE finds: a closed-shell molecule with exact symmetry is written "
              "with its unique atoms, on CRYSTAL's axes for that group"),
        ("2", "NONE - Write every atom where the file has it (point group 1)"),
        ("3", "Name a point group (1-47, CRYSTAL23 manual Appendix A.4)"),
    ]
    print("\nSymmetry of the molecule (the group found is printed when the deck is written):")
    for key, desc in symmetry_options:
        print(f"{key}. {desc}")
    default = "1" if LOW_DIM_SYMMETRY_DEFAULT.get("MOLECULE") == "AUTO" else "2"
    choice = get_user_choice("Symmetry of the molecule", symmetry_options, default)
    if choice == "3":
        from .d12_constants import stop_if_out_of_step
        invalid = 0
        while True:
            # Enter is 1 (every atom, no symmetry): a value question always has a default, and Setup's row
            # for the number exists only once the question has been answered
            answer = input("Point group number (1-47) [1]: ").strip() or "1"
            if answer.isdigit() and 1 <= int(answer) <= 47:
                return {"point_group": int(answer)}
            invalid += 1
            stop_if_out_of_step(invalid, "Point group number (1-47) [1]: ", "a whole number from 1 to 47")
            print("Enter a whole number from 1 to 47.")
    return {"low_dim_symmetry": {"1": "AUTO", "2": "NONE"}[choice]}


def ask_chain_symmetry() -> Dict[str, Any]:
    """The symmetry of a POLYMER deck written from a structure file: ``low_dim_symmetry`` (AUTO, the default:
    the rod group MACE finds; NONE: the deck written before), or a named ``rod_group``."""
    from mace.utils.lowdim_groups import LOW_DIM_SYMMETRY_DEFAULT
    symmetry_options = [
        ("1", "AUTO - Use the rod group MACE finds: a closed-shell chain with exact symmetry is written "
              "with its unique atoms, on CRYSTAL's axes for that group"),
        ("2", "NONE - Write every atom where the file has it (rod group 1)"),
        ("3", "Name a rod group (1-99, CRYSTAL23 manual Appendix A.3)"),
    ]
    print("\nSymmetry of the chain (the group found is printed when the deck is written):")
    for key, desc in symmetry_options:
        print(f"{key}. {desc}")
    default = "1" if LOW_DIM_SYMMETRY_DEFAULT.get("POLYMER") == "AUTO" else "2"
    choice = get_user_choice("Symmetry of the chain", symmetry_options, default)
    if choice == "3":
        from .d12_constants import stop_if_out_of_step
        invalid = 0
        while True:
            # Enter is 1 (every atom, no symmetry), as for a molecule's point group number
            answer = input("Rod group number (1-99) [1]: ").strip() or "1"
            if answer.isdigit() and 1 <= int(answer) <= 99:
                return {"rod_group": int(answer)}
            invalid += 1
            stop_if_out_of_step(invalid, "Rod group number (1-99) [1]: ", "a whole number from 1 to 99")
            print("Enter a whole number from 1 to 99.")
    return {"low_dim_symmetry": {"1": "AUTO", "2": "NONE"}[choice]}


def ask_freq_rod_group() -> Dict[str, Any]:
    """The rod group of a chain's FREQ or QHA deck, asked only for a chain in a rod group above 1:
    ``freq_rod_group`` NONE (the default: rod group 1 with every atom, NewCifToD12.ROD_FREQ_GROUP1) or KEEP."""
    choices = [
        ("1", "NONE - Rod group 1 with every atom (CRYSTAL23 gave wrong modes in rod groups with a screw axis)"),
        ("2", "KEEP - The chain's rod group"),
    ]
    print("\nSymmetry of the frequency deck (a chain in a rod group):")
    for key, desc in choices:
        print(f"{key}. {desc}")
    return {"freq_rod_group": {"1": "NONE", "2": "KEEP"}[get_user_choice("Symmetry of the frequency deck",
                                                                         choices, "1")]}


def configure_symmetry_handling(from_crystal_output: bool = False) -> Dict[str, Any]:
    """Configure how to handle crystal symmetry
    
    Args:
        from_crystal_output: If True, we're configuring from CRYSTAL output (CRYSTALOptToD12 mode)
    """
    symmetry_config = {}
    
    # Show default symmetry settings
    print("\n" + "="*60)
    print("DEFAULT SYMMETRY SETTINGS")
    print("="*60)
    if from_crystal_output:
        print("Symmetry handling: Preserve from CRYSTAL calculation")
        print("Atom writing: Write unique atoms only (use symmetry operations)")
        print("Validate symmetry: No")
        print("Trigonal axes: AUTO - Use setting from calculation")
        print("Origin choice: AUTO - as in the calculation")
    else:
        print("Symmetry handling: CIF - Use symmetry as defined in the CIF file")
        print("Atom writing: Write unique atoms only (use symmetry operations)")
        print("Validate symmetry: No")
        print("Trigonal axes: AUTO - Use setting as detected in CIF")
        print("Origin choice: AUTO - as the CIF's atom positions determine it")
    print("="*60)
    
    # Ask if user wants to use defaults
    use_defaults = yes_no_prompt("\nUse these default symmetry settings?", "yes")
    
    if use_defaults:
        # Set all defaults
        if from_crystal_output:
            symmetry_config["symmetry_handling"] = "PRESERVE"
            symmetry_config["write_full_cell"] = False
            symmetry_config["validate_symmetry"] = False
            symmetry_config["trigonal_axes"] = "AUTO"
        else:
            symmetry_config["symmetry_handling"] = "CIF"
            symmetry_config["write_full_cell"] = False
            symmetry_config["validate_symmetry"] = False
            symmetry_config["trigonal_axes"] = "AUTO"
    else:
        # Custom symmetry configuration
        if from_crystal_output:
            sym_options = [
                ("1", "PRESERVE - Keep symmetry from CRYSTAL calculation"),
                ("2", "SPGLIB - Re-analyze symmetry with spglib"),
                ("3", "P1 - Use P1 symmetry (all atoms explicit)")
            ]
            
            symmetry_map = {
                "1": "PRESERVE",
                "2": "SPGLIB",
                "3": "P1"
            }
        else:
            sym_options = [
                ("1", "CIF - Use symmetry as defined in the CIF file"),
                ("2", "SPGLIB - Use spglib to analyze symmetry"),
                ("3", "P1 - Use P1 symmetry (all atoms explicit)")
            ]
            
            symmetry_map = {
                "1": "CIF",
                "2": "SPGLIB",
                "3": "P1"
            }
        
        print("\nSelect symmetry handling:")
        for key, desc in sym_options:
            print(f"{key}. {desc}")
        
        choice = get_user_choice("Select symmetry handling", sym_options, "1")
        symmetry_config["symmetry_handling"] = symmetry_map[choice]
        
        # Additional symmetry questions if not using P1
        if symmetry_config["symmetry_handling"] != "P1":
            # Atom writing options
            atom_options = [
                ("1", "Write unique atoms only (use symmetry operations)"),
                ("2", "Write full unit cell (all atoms explicit)")
            ]
            
            print("\nAtom writing options:")
            for key, desc in atom_options:
                print(f"{key}. {desc}")
            
            atom_choice = get_user_choice("Atom writing options", atom_options, "1")
            symmetry_config["write_full_cell"] = (atom_choice == "2")
            
            # Validate symmetry operations
            symmetry_config["validate_symmetry"] = yes_no_prompt(
                "\nValidate symmetry operations?",
                "no"
            )
            
            # Trigonal axes preference
            if symmetry_config["symmetry_handling"] == "CIF":
                trig_options = [
                    ("1", "AUTO - Use setting as detected in CIF"),
                    ("2", "HEXAGONAL - Force hexagonal axes"),
                    ("3", "RHOMBOHEDRAL - Force rhombohedral axes")
                ]
                
                print("\nTrigonal axes preference (for rhombohedral space groups):")
                for key, desc in trig_options:
                    print(f"{key}. {desc}")
                
                trig_choice = get_user_choice("Trigonal axes preference", trig_options, "1")
                
                trig_map = {"1": "AUTO", "2": "HEXAGONAL", "3": "RHOMBOHEDRAL"}
                symmetry_config["trigonal_axes"] = trig_map[trig_choice]
            elif symmetry_config["symmetry_handling"] == "PRESERVE":
                # For PRESERVE mode, always use AUTO
                symmetry_config["trigonal_axes"] = "AUTO"
                print("\n(Trigonal axes will be preserved from the original calculation)")
            else:
                # Set default for SPGLIB method
                symmetry_config["trigonal_axes"] = "AUTO"
            
            # A CIF in another setting of its space group than the one CRYSTAL reads from the number
            if not from_crystal_output:
                setting_options = [
                    ("1", "STANDARDIZE - Write the deck in the standard setting and say what changed"),
                    ("2", "REFUSE - Write no deck for such a CIF")
                ]

                print("\nA CIF in a non-standard setting, origin or axes of its space group:")
                for key, desc in setting_options:
                    print(f"{key}. {desc}")

                setting_choice = get_user_choice("Non-standard setting", setting_options, "1")
                symmetry_config["nonstandard_setting"] = {"1": "STANDARDIZE", "2": "REFUSE"}[setting_choice]

                # Read as...: the setting a CIF without symmetry operators is in, when the file does not say
                print("\nA CIF without symmetry operators is read in the setting it names; to say another one, "
                      "enter standard, a choice code (cab, b2, ...), origin1, origin2, hexagonal or rhombohedral:")
                answer = input("Setting the CIF's coordinates are in [as the file says]: ").strip()
                if answer:
                    symmetry_config["cif_setting"] = answer

            # High symmetry space group origins
            print("\nFor space groups with multiple origins (e.g., 227-Fd-3m):")
            print("  Standard (ITA Origin 2, CRYSTAL '0 0 0'): Si at (1/8,1/8,1/8), 36 operators")
            print("  Alternate (ITA Origin 1, CRYSTAL '0 0 1'): Si at (0,0,0), 24 operators")
            
            origin_options = [
                ("1", "AUTO - Use origin as detected in CIF"),
                ("2", "STANDARD - Force standard origin (ITA Origin 2)"),
                ("3", "ALTERNATE - Force alternate origin (ITA Origin 1)")
            ]
            
            print("\nSelect origin choice:")
            for key, desc in origin_options:
                print(f"{key}. {desc}")
            
            origin_choice = get_user_choice("Select origin choice", origin_options, "1")
            
            origin_map = {"1": "AUTO", "2": "STANDARD", "3": "ALTERNATE"}
            symmetry_config["origin_choice"] = origin_map[origin_choice]
        else:
            # P1 doesn't need these settings
            symmetry_config["write_full_cell"] = True  # P1 always writes full cell
            symmetry_config["validate_symmetry"] = False
            symmetry_config["trigonal_axes"] = "AUTO"
            symmetry_config["origin_choice"] = "AUTO"
    
    return symmetry_config


def configure_print_options() -> List[str]:
    """Configure CRYSTAL print options"""
    print("\nSelect print options (space-separated numbers):")
    
    for key, desc in PRINT_OPTIONS.items():
        print(f"{key}. {desc}")
    
    choices = input("Enter choices (e.g., 1 3 5): ").strip().split()
    
    # Validate choices
    valid_choices = []
    for choice in choices:
        if choice in PRINT_OPTIONS:
            valid_choices.append(choice)
    
    return valid_choices


def save_options_to_file(options: Dict[str, Any], filename: str):
    """Save calculation options to JSON file"""
    try:
        from .basis_library import portable_options
        with open(filename, 'w') as f:
            # a bundled basis library by name, so the file works elsewhere
            json.dump(portable_options(options), f, indent=2)
        print(f"\nOptions saved to {filename}")
    except Exception as e:
        print(f"Error saving options: {e}")


def load_options_from_file(filename: str) -> Optional[Dict[str, Any]]:
    """Load calculation options from JSON file"""
    try:
        with open(filename, 'r') as f:
            options = json.load(f)
        print(f"\nOptions loaded from {filename}")
        return options
    except Exception as e:
        print(f"Error loading options: {e}")
        return None


def interactive_d12_configuration(mode: str = "new", 
                                current_settings: Optional[Dict[str, Any]] = None,
                                shared_mode: bool = False) -> Dict[str, Any]:
    """Main entry point for interactive D12 configuration
    
    Args:
        mode: Configuration mode - "new" for CIF->D12, "current" for OUT->D12
        current_settings: Current settings if mode is "current"
        shared_mode: If True, configure shared settings for batch processing
        
    Returns:
        dict: Complete configuration options
    """
    print("\n" + "="*60)
    print("CRYSTAL D12 INPUT FILE CONFIGURATION")
    print("="*60)
    
    if mode == "new":
        if shared_mode:
            print("\nConfiguring shared settings for batch processing...")
            options = get_shared_calculation_options()
        else:
            options = get_calculation_options_new()
    else:
        if current_settings is None:
            raise ValueError("Current settings required for 'current' mode")
        options = get_calculation_options_from_current(current_settings, shared_mode)
    
    # Add additional configuration that's common to both modes
    # Note: Symmetry handling is now configured within get_calculation_options_new()
    
    # Print options
    if yes_no_prompt("\nConfigure print options?", "no"):
        options["print_options"] = configure_print_options()
    
    # Ghost atoms (if needed)
    if yes_no_prompt("\nAdd ghost atoms?", "no"):
        options["ghost_atoms"] = configure_ghost_atoms()
    
    # External pressure
    if yes_no_prompt("\nApply external pressure?", "no"):
        options["external_pressure"] = configure_external_pressure()
    
    # Save options
    if yes_no_prompt("\nSave these options to file?", "no"):
        filename = input("Enter filename (default: d12_options.json): ").strip()
        if not filename:
            filename = "d12_options.json"
        save_options_to_file(options, filename)
    
    return options


def configure_ghost_atoms() -> Dict[str, Any]:
    """Configure ghost atom settings"""
    ghost_config = {}
    
    ghost_options = [
        ("1", "Add ghost atoms above surface"),
        ("2", "Add ghost atoms at specific positions"),
        ("3", "Convert specific atoms to ghosts")
    ]
    
    print("\nGhost atom configuration:")
    for key, desc in ghost_options:
        print(f"{key}. {desc}")
    
    choice = get_user_choice("Ghost atom configuration", ghost_options, "1")
    
    if choice == "1":
        ghost_config["type"] = "surface"
        distance = safe_float(
            input("Distance above surface (Angstrom, default: 2.0): ").strip(),
            2.0
        )
        ghost_config["distance"] = distance
        
    elif choice == "2":
        ghost_config["type"] = "positions"
        positions = []
        print("Enter ghost atom positions (empty line to finish):")
        while True:
            pos_str = input("Position (x y z): ").strip()
            if not pos_str:
                break
            try:
                x, y, z = map(float, pos_str.split())
                positions.append([x, y, z])
            except:
                _note_refused()
                print("Invalid format. Use: x y z")
        ghost_config["positions"] = positions
        
    else:  # choice == "3"
        ghost_config["type"] = "convert"
        atom_nums = input("Atom numbers to convert (space-separated): ").strip()
        try:
            ghost_config["atom_numbers"] = [int(x) for x in atom_nums.split()]
        except:
            _note_refused()
            print("Invalid atom numbers, skipping ghost atom configuration")
            return {}
    
    return ghost_config


def configure_external_pressure() -> Dict[str, float]:
    """Configure external pressure settings"""
    print("\nExternal pressure configuration:")
    
    pressure = safe_float(
        input("Pressure in GPa (default: 0.0): ").strip(),
        0.0
    )
    
    return {"pressure": pressure}


_NO_ANSWER = object()

# LEVSHIFT ISHIFT ILOCK offered when the parent deck had no LEVSHIFT of its own:
# a 0.5 Hartree shift, locked.
_NEW_LEVSHIFT_DEFAULT = (5, 1)


def _ask_levshift(default):
    """Read one "ISHIFT ILOCK" answer; blank keeps ``default``.

    Anything else is asked again (and stops a piped run after three tries):
    a 1.1.1 answer file gives the shift and the cycles on two lines, and
    those used to fall back to the default and shift every later answer.
    """
    from .d12_constants import stop_if_out_of_step
    prompt = f"LEVSHIFT ISHIFT ILOCK [{default[0]} {default[1]}]: "
    invalid = 0
    while True:
        answer = input(prompt).strip()
        if not answer:
            return tuple(default)
        try:
            parts = [int(x) for x in answer.split()]
        except ValueError:
            parts = []
        if len(parts) == 2 and parts[1] in (0, 1):
            return tuple(parts)
        invalid += 1
        stop_if_out_of_step(invalid, prompt, "two whole numbers, ISHIFT and ILOCK (0 or 1)")
        print("Enter ISHIFT and ILOCK as two whole numbers, e.g. 5 1 (blank keeps the default).")


def _ask_positive_int(prompt, default):
    """Read a positive whole number; blank keeps ``default``, anything else asks again."""
    from .d12_constants import stop_if_out_of_step
    invalid = 0
    while True:
        answer = input(prompt).strip()
        if not answer:
            return default
        try:
            value = int(answer)
        except ValueError:
            value = 0
        if value > 0:
            return value
        invalid += 1
        stop_if_out_of_step(invalid, prompt, "a positive whole number")
        print("Enter a positive whole number (blank keeps the default).")


def _parent_levshift(options: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """The parent deck's LEVSHIFT (ISHIFT, ILOCK) from scf_settings, or None."""
    levshift = (options.get("scf_settings") or {}).get("levshift")
    try:
        if levshift and len(levshift) >= 2:
            return int(levshift[0]), int(levshift[1])
    except (TypeError, ValueError):
        pass
    return None


def configure_advanced_electronic_settings(options: Dict[str, Any], show_current: bool = False,
                                          force_configure: bool = False,
                                          magnetic: Optional[Callable[..., None]] = None) -> Dict[str, Any]:
    """Configure advanced electronic and convergence settings

    Groups together:
    - Spin polarization and SPINLOCK
    - Fermi smearing
    - LEVSHIFT
    - SCF settings (MAXCYCLE, FMIXING, etc.)

    Args:
        options: Current configuration options
        show_current: If True, user already saw current settings, just ask to use them
        force_configure: If True, skip prompts and go directly into configuration mode

    Returns:
        Dictionary with advanced settings
    """
    advanced_config = {}

    if force_configure:
        # Skip all prompts and go directly into configuration
        use_current = False
    elif show_current:
        # User already saw current settings, just ask if they want to use them
        # Don't show defaults or current again
        use_current = yes_no_prompt("\nUse these current advanced settings?", "yes")
    else:
        # Show defaults (old behavior)
        print("\n" + "="*60)
        print("DEFAULT ADVANCED ELECTRONIC AND CONVERGENCE SETTINGS")
        print("="*60)
        print("Spin polarization: Yes")
        print("SPINLOCK: 0 (automatic spin optimization)")
        print("Fermi smearing: No")
        print("LEVSHIFT: None")
        print("SCF method: DIIS")
        print("SCF max cycles: 800")
        print("FMIXING: 30%")
        print("PPAN: Yes (Mulliken population analysis)")
        print("BIPOSIZE/EXCHSIZE: 110000000/110000000")
        print("="*60)

        use_current = yes_no_prompt("\nUse these default advanced settings?", "yes")
    
    if use_current and show_current:
        # Keep all current settings
        # Extract existing advanced settings from options
        advanced_config["spin_polarized"] = options.get("spin_polarized", True)
        advanced_config["is_spin_polarized"] = options.get("is_spin_polarized", True)
        advanced_config["spinlock"] = options.get("spinlock", 0)
        advanced_config["smearing"] = options.get("smearing")
        advanced_config["use_smearing"] = options.get("use_smearing", False)
        advanced_config["smearing_width"] = options.get("smearing_width", 0.0)
        
        # Get SCF settings
        current_scf = options.get("scf_settings", {})
        advanced_config["scf_settings"] = {
            "method": current_scf.get("method", "DIIS"),
            "maxcycle": current_scf.get("maxcycle", 800),
            "fmixing": current_scf.get("fmixing", 30),
            "ppan": current_scf.get("ppan", ppan_default(options)),
            "biposize": current_scf.get("biposize", 110000000),
            "exchsize": current_scf.get("exchsize", 110000000)
        }
        
        # Copy any additional SCF settings
        if current_scf.get("histdiis"):
            advanced_config["scf_settings"]["histdiis"] = current_scf["histdiis"]
        if current_scf.get("broyden_w0"):
            advanced_config["scf_settings"]["broyden_w0"] = current_scf["broyden_w0"]
        
        # Copy LEVSHIFT if present
        if options.get("levshift"):
            advanced_config["levshift"] = options["levshift"]
        
        # Compatibility keys
        advanced_config["scf_method"] = advanced_config["scf_settings"]["method"]
        advanced_config["scf_maxcycle"] = advanced_config["scf_settings"]["maxcycle"]
        advanced_config["fmixing"] = advanced_config["scf_settings"]["fmixing"]
    elif use_current and not show_current:
        # Set all defaults. Derive spin from the source settings rather than
        # hardcoding True (which injected SPIN into closed-shell re-runs, e.g.
        # SPIN on diamond): the parser sets spin_polarized=False when the source
        # .d12 has no SPIN keyword and True when it does, so this preserves the
        # source's open/closed-shell state. Mirrors the show_current branch above.
        advanced_config["spin_polarized"] = options.get("spin_polarized", True)
        advanced_config["is_spin_polarized"] = options.get(
            "is_spin_polarized", advanced_config["spin_polarized"])
        advanced_config["spinlock"] = 0
        advanced_config["smearing"] = None
        advanced_config["use_smearing"] = False
        advanced_config["smearing_width"] = 0.0
        advanced_config["scf_settings"] = {
            "method": "DIIS",
            "maxcycle": 800,
            "fmixing": 30,
            "ppan": True,
            "biposize": 110000000,
            "exchsize": 110000000
        }
        advanced_config["scf_method"] = "DIIS"
        advanced_config["scf_maxcycle"] = 800
        advanced_config["fmixing"] = 30
    else:
        # Custom advanced settings
        # Use wrapper functions that show current settings as defaults
        spin_config = configure_spin_polarization_with_defaults(options)
        if magnetic is not None and spin_config.get("spin_polarized"):
            magnetic(options)   # Magnetic order (MAG-SPEC 6.2), after the spin question answered yes
        advanced_config.update(spin_config)
        advanced_config["is_spin_polarized"] = spin_config.get("spin_polarized", True)
        
        # Smearing (if metallic and periodic)
        # Get dimensionality from options or use default
        dimensionality = options.get("dimensionality", "CRYSTAL")
        if dimensionality in ["SLAB", "CRYSTAL", "POLYMER"]:
            smear_config = configure_smearing_with_defaults(options)
            advanced_config["smearing"] = smear_config.get("smearing_width", 0.0)
            advanced_config["use_smearing"] = smear_config.get("use_smearing", False)
            advanced_config["smearing_width"] = smear_config.get("smearing_width", 0.0)
        else:
            # Molecules don't need smearing
            advanced_config["smearing"] = None
            advanced_config["use_smearing"] = False
            advanced_config["smearing_width"] = 0.0
        
        # LEVSHIFT
        print("\n=== LEVEL SHIFTING ===")
        current_levshift = options.get("levshift", {})
        has_levshift = bool(current_levshift)
        default_levshift = "yes" if has_levshift else "no"

        # The parent deck's LEVSHIFT record (ISHIFT ILOCK, as parsed into
        # scf_settings) is the default of this prompt, and the answer is final:
        # the caller used to re-add the parent's record after an explicit "no".
        parent_levshift = _parent_levshift(options)
        levshift_answer = _NO_ANSWER
        if parent_levshift:
            print(f"Current: LEVSHIFT {parent_levshift[0]} {parent_levshift[1]}")
            if yes_no_prompt("Use level shifting (for difficult SCF convergence)?", "yes"):
                levshift_answer = _ask_levshift(parent_levshift)
            else:
                levshift_answer = None
        elif yes_no_prompt("Use level shifting (for difficult SCF convergence)?", default_levshift):
            # A "yes" here used to be stored as options["levshift"], a dict the
            # deck writer never reads, so the answer was silently lost. The
            # answer is now the LEVSHIFT record itself: ISHIFT (in 0.1 Hartree)
            # and ILOCK (1 keeps the shift on, 0 releases it).
            print("LEVSHIFT takes ISHIFT (the shift in units of 0.1 Hartree) and ILOCK (1 = lock, 0 = no lock)")
            levshift_answer = _ask_levshift(_NEW_LEVSHIFT_DEFAULT)
        
        # SCF settings - use wrapper to show current settings
        scf_config = configure_scf_settings_with_defaults(options.get("scf_settings", {}),
                                                          parent_ppan=ppan_default(options))
        # Advanced SCF options if using DIIS
        if scf_config.get("method") == "DIIS":
            # The parent deck's HISTDIIS is the default. The answer is final:
            # "no" writes no HISTDIIS (the deck writer used to add HISTDIIS 100
            # whatever the answer). A parent parsed without a HISTDIIS record
            # carries histdiis=None; one we know nothing about falls back to 100.
            parent_scf = options.get("scf_settings") or {}
            current_histdiis = parent_scf.get("histdiis", 100)
            if current_histdiis:
                default_hist = "yes"
                print(f"\nCurrent HISTDIIS: {current_histdiis}")
            else:
                default_hist = "no"
            
            if yes_no_prompt("\nUse HISTDIIS (keep more SCF history)?", default_hist):
                hist_default = current_histdiis if current_histdiis else 100
                scf_config["histdiis"] = _ask_positive_int(
                    f"HISTDIIS size [{hist_default}]: ", hist_default)
            else:
                scf_config["histdiis"] = None

        # Direct SCF (decision 58), the SCF block's last question: No writes NODIRECT (manual p. 123);
        # only a No, or a value the settings already held, is recorded
        current_scf = options.get("scf_settings") or {}
        invalid = 0
        while True:
            direct = yes_no_prompt("\nDirect SCF (SCFDIR)?", "yes" if current_scf.get("scf_direct", True) else "no")
            if direct or not options.get("soc"):
                break
            # a SOC deck: No is not available (the two-component writer refuses NODIRECT), and the question is asked
            # again, as a menu's grayed choice is
            print(f"No is not available: {SOC_SCFDIR_ONLY}")
            invalid += 1
            from .d12_constants import stop_if_out_of_step
            stop_if_out_of_step(invalid, "Direct SCF (SCFDIR)?", "yes")
        if not direct or "scf_direct" in current_scf:
            scf_config["scf_direct"] = direct
        
        # Additional SCF options - already handled by configure_scf_settings_with_defaults
        # The wrapper function already asked about PPAN and BIPOSIZE/EXCHSIZE
        
        if levshift_answer is not _NO_ANSWER:
            scf_config["levshift"] = levshift_answer  # None = explicitly off
        # a MAXCYCLE typed other than the one offered is written as given, also on a FREQ or module
        # deck below the 200 cycles it otherwise gets (opt2d12; decision 58, with its warning)
        if str(scf_config.get("maxcycle")) != str((options.get("scf_settings") or {}).get("maxcycle", 800)):
            advanced_config["scf_maxcycle_explicit"] = True
        advanced_config["scf_settings"] = scf_config
        # Add compatibility keys
        advanced_config["scf_method"] = scf_config.get("method", "DIIS")
        advanced_config["scf_maxcycle"] = scf_config.get("maxcycle", 800)
        advanced_config["fmixing"] = scf_config.get("fmixing", 30)

        # The dispersion form and the gCP correction (CRY-KW1): only an answer that changes them is recorded
        form = ask_dispersion_form(options)
        if form is not None:
            advanced_config["dispersion_form"] = form
        gcp = ask_gcp(options)
        if gcp is not None:
            advanced_config["gcp"] = gcp

    return advanced_config


def ask_dispersion_form(options: Dict[str, Any]) -> Optional[str]:
    """The dispersion form question for ``options`` (its method, functional and D3 answer; a follow-up's parent
    form as ``options["dispersion_form"]``): the form to record, or None when nothing is recorded.

    The dispersion form (CRY-KW1, round 69 item 3), asked when D3 is on for a functional the
    manual parametrizes (p. 150): D3(BJ), the "-D3" keyword written before, is the default, a
    parent's form on a follow-up. D3(BJ) over no form records nothing (the options as before).
    A form CRYSTAL23 refuses with the functional is listed, not offered, with CRYSTAL's reason.
    """
    from .d12_constants import (DISPERSION_FORMS, DEFAULT_DISPERSION_FORM, dispersion_forms_for,
                                dispersion_form_refusals)
    forms = dispersion_forms_for(options)
    if forms:
        refused = dispersion_form_refusals(options)
        listed = list(DISPERSION_FORMS)
        current = options.get("dispersion_form") or DEFAULT_DISPERSION_FORM
        menu = [(str(i), DISPERSION_FORMS[name][0]) for i, name in enumerate(listed, 1)]
        print("\n=== DISPERSION FORM ===")
        for (key, label), name in zip(menu, listed):
            print(f"{key}. {label}" + (f" (not available: {refused[name]})" if name in refused else ""))
        default = str(listed.index(current) + 1) if current in forms else "1"
        chosen = listed[int(get_user_choice("Select dispersion form", menu, default)) - 1]
        invalid = 0
        while chosen in refused:
            print(f"{DISPERSION_FORMS[chosen][0]} is not available: {refused[chosen]}")
            invalid = freq_loose_rejected(invalid, "Select dispersion form", str(len(listed)))
            chosen = listed[int(get_user_choice("Select dispersion form", menu, default)) - 1]
        if options.get("dispersion_form") or chosen != DEFAULT_DISPERSION_FORM:
            return chosen
    return None


def ask_gcp(options: Dict[str, Any]) -> Optional[str]:
    """The gCP question for ``options`` (its method, functional and basis set; a follow-up's parent gCP records and
    choice in ``options``): the choice to record, or None when nothing is recorded.

    The gCP correction (CRY-KW1, K3 (a)): "1. None / 2. gCP (automatic, GCPAUTO)", the second listed
    as not available, with the reason, where CRYSTAL23 has no gCP parameters (d12_constants.gcp_refusal).
    Default None, or the parent's gCP records on a follow-up; only a change is recorded ("gcp").
    A GCPAUTO parent moved to another functional or basis set CRYSTAL23 has gCP parameters for
    defaults to GCPAUTO (the follow-up rule, as the dispersion form keeps the parent's form);
    a parent's hand-written GCP block is kept only with its own functional and basis set.
    """
    from .d12_constants import GCP_OPTIONS, gcp_asked, gcp_refusal, parent_gcp_kept
    if gcp_asked(options):
        kept = parent_gcp_kept(options)
        why = None if kept else gcp_refusal(options)     # a parent's own records are written as written
        parent_auto = [str(r).strip().upper() for r in options.get("custom_gcp") or ()] == ["GCPAUTO"]
        listed = list(GCP_OPTIONS)
        menu = [(str(i), GCP_OPTIONS[name]) for i, name in enumerate(listed, 1)]
        print("\n=== gCP CORRECTION ===")
        for (key, label), name in zip(menu, listed):
            print(f"{key}. {label}" + (f" (not available: {why})" if name == "GCPAUTO" and why else ""))
        current = options.get("gcp") or ("GCPAUTO" if kept or (parent_auto and not why) else "NONE")
        default = "2" if current == "GCPAUTO" and not why else "1"
        chosen = listed[int(get_user_choice("Select gCP correction", menu, default)) - 1]
        invalid = 0
        while chosen == "GCPAUTO" and why:
            print(f"{GCP_OPTIONS[chosen]} is not available: {why}")
            invalid = freq_loose_rejected(invalid, "Select gCP correction", str(len(listed)))
            chosen = listed[int(get_user_choice("Select gCP correction", menu, default)) - 1]
        if options.get("gcp") or chosen != ("GCPAUTO" if kept else "NONE"):
            return chosen
    return None


def display_configuration_summary(options: Dict[str, Any]):
    """Display a summary of the configured options"""
    print("\n" + "="*60)
    print("CONFIGURATION SUMMARY")
    print("="*60)
    
    # Basic settings
    print(f"\nCalculation Type: {options.get('calculation_type', 'Unknown')}")
    print(f"Method: {options.get('method_type', 'Unknown')}")
    if options.get('functional'):
        print(f"Functional: {options['functional']}")
    print(f"Basis Set: {options.get('basis_set', 'Unknown')}")
    
    # SCF settings
    if 'shrink' in options:
        print(f"\nSHRINK: {options['shrink'][0]} {options['shrink'][1]}")
    if options.get('method_type') == 'DFT' and 'dft_grid' in options:
        print(f"DFT Grid: {options['dft_grid']}")
    
    # Tolerances
    if 'tolerances' in options:
        tol = options['tolerances']
        print(f"\nTOLINTEG: {' '.join(map(str, tol.get('tolinteg', [])))}")
        print(f"TOLDEE: {tol.get('toldee', 7)}")
    
    # Additional settings
    if 'dispersion' in options and options['dispersion']:
        print(f"\nDispersion: {options['dispersion']}")
    if 'spin_polarized' in options and options['spin_polarized']:
        print(f"Spin Polarized: Yes")
    
    # Calculation-specific settings
    if options.get('calculation_type') == 'OPT' and 'optimization_settings' in options:
        opt = options['optimization_settings']
        print(f"\nOptimization Type: {describe_opt_type(opt.get('type', 'FULLOPTG'))}")
        print(f"Max Cycles: {opt.get('maxcycle', 800)}")
        print(f"Convergence: {opt.get('convergence', 'TIGHTOPT')}")
    
    elif options.get('calculation_type') == 'FREQ' and 'frequency_settings' in options:
        freq = options['frequency_settings']
        print(f"\nFrequency Type: {freq.get('type', 'FREQCALC')}")
        if freq.get('type') == 'ANHARM':
            print(f"Anharmonic Mode: {freq.get('anharm_mode', 'AUTOMATIC')}")
    
    print("="*60)