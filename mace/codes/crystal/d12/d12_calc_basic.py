#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Basic Calculation Configuration Module for CRYSTAL23
---------------------------------------------------
This module handles single point (SP) and optimization (OPT) calculations.

This is part of the refactored D12 creation system where calculation-specific
logic is separated into dedicated modules for better maintainability.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group
"""

import functools
from typing import Dict, Any, Optional

from .d12_constants import (OPT_CONVERGENCE_PRESETS, opt_convergence, scf_tolerances,
                           describe_opt_preset, describe_scf_preset,
                           KEEP_PARENT_OPTION, describe_opt_values, OPT_TARGET)

# Opt-in "press b to go back" navigation + crash-safe back-aware readers. Falls back to
# plain input() behavior if menu_nav is unavailable.
try:
    from .menu_nav import (run_with_back as _run_with_back, nav_read as _nav_read,
                           note_refused as _note_refused,
                          nav_int as _nav_int, nav_float as _nav_float)
except Exception:  # pragma: no cover - defensive fallback
    def _run_with_back(flow_fn):
        return flow_fn()

    def _nav_read(prompt="", valid_set=None):
        return input(prompt)

    def _nav_int(prompt="", default=None, choices=None):
        while True:
            r = input(prompt).strip()
            if not r and default is not None:
                return int(default)
            try:
                return int(r)
            except ValueError:
                print("Please enter a whole number.")

    def _nav_float(prompt="", default=None):
        while True:
            r = input(prompt).strip()
            if not r and default is not None:
                return float(default)
            try:
                return float(r)
            except ValueError:
                print("Please enter a number.")

    def _note_refused(question=""):
        pass


# ============================================================
# Single Point Calculations
# ============================================================

def configure_single_point(*args, **kwargs):
    """Single-point configuration with 'press b to go back' navigation (opt-in).

    Thin wrapper: the questionnaire body lives in _configure_single_point_impl and is
    run through the back controller. Outside an interactive TTY this is a direct call.
    """
    return _run_with_back(lambda: _configure_single_point_impl(*args, **kwargs))


def _configure_single_point_impl(current_settings: Optional[Dict[str, Any]] = None,
                          shared_mode: bool = False) -> Dict[str, Any]:
    """
    Get single point calculation configuration from user.
    
    Args:
        current_settings: Current settings extracted from files (for CRYSTALOptToD12)
        shared_mode: If True, configuration will be used for multiple files
        
    Returns:
        Dict containing SP calculation settings
    """
    from .d12_constants import yes_no_prompt
    
    sp_config = {}
    
    # For SP, ask if user wants tight convergence with detailed information
    print("\nConvergence tolerance options for SP calculation:")
    print(f"  Standard: {describe_scf_preset('1')}")
    print(f"  Tight (recommended for accurate energies): {describe_scf_preset('2')}")
    print(f"  Very tight (high precision): {describe_scf_preset('3')}")
    
    use_tight = yes_no_prompt(
        "\nUse tight convergence for SP calculation?",
        "no"
    )
    
    if use_tight:
        sp_config["tolerances"] = scf_tolerances("2")
        sp_config["use_tight_sp"] = True
        print(f"Using tight convergence tolerances: {describe_scf_preset('2')}")
    else:
        # Use default tolerances
        sp_config["use_tight_sp"] = False
        
    return sp_config


def get_sp_configuration(current_settings: Optional[Dict[str, Any]] = None, 
                        shared_mode: bool = False) -> Dict[str, Any]:
    """Legacy function name for compatibility"""
    return configure_single_point(current_settings, shared_mode)


def write_sp_calculation(f, calc_settings: Dict[str, Any]):
    """
    Write single point calculation section to D12 file.
    
    For SP calculations, there's no specific calculation block to write
    (unlike OPT which has OPTGEOM or FREQ which has FREQCALC).
    The SP calculation is defined by the absence of these blocks.
    
    Args:
        f: File handle
        calc_settings: Dictionary containing all calculation settings
    """
    # SP calculations don't need any special calculation-specific keywords
    # The calculation type is implicit - if there's no OPTGEOM or FREQCALC,
    # CRYSTAL performs a single point calculation
    pass


# ============================================================
# Optimization Calculations
# ============================================================

# Optimization types
OPT_TYPES = {
    "1": "FULLOPTG",
    "2": "CELLONLY", 
    "3": "ATOMONLY",  # ITATOCELL is not a CRYSTAL keyword (manual sec. 7.3.1)
    "4": "ITATOCEL",
    "5": "CVOLOPT",
    "6": "INTREDUN",
}

# Default optimization settings: the Standard convergence preset
DEFAULT_OPT_SETTINGS = {
    "type": "FULLOPTG",
    "convergence": "Standard",
    **opt_convergence("1"),
}


# CRYSTAL's own OPTGEOM defaults, used to place a parent that leaves a
# tolerance out on the convergence menu (it runs with these values).
_CRYSTAL_OPT_DEFAULTS = {"toldeg": 0.0003, "toldex": 0.0012, "toldee": 7}

_OPT_PRESETS = {
    level: {k: preset[k] for k in ("toldeg", "toldex", "toldee")}
    for level, preset in OPT_CONVERGENCE_PRESETS.items()
}


def _opt_value(opt_settings, key):
    """An OPTGEOM value under either key spelling ("toldeg" or "TOLDEG"), or None."""
    if not isinstance(opt_settings, dict):
        return None
    value = opt_settings.get(key)
    if value is None:
        value = opt_settings.get(key.upper())
    return value


def _opt_preset_for(opt_settings):
    """The convergence-menu choice matching a parent's OPTGEOM tolerances.

    "0"-"3" for a preset (0 is Loose), "keep" when they match none. A tolerance the
    parent leaves out counts as CRYSTAL's default, which is what it ran with.
    """
    effective = {}
    for key, crystal_default in _CRYSTAL_OPT_DEFAULTS.items():
        value = _opt_value(opt_settings, key)
        try:
            effective[key] = float(value) if value is not None else float(crystal_default)
        except (TypeError, ValueError):
            return "keep"
    for choice, preset in _OPT_PRESETS.items():
        if all(abs(effective[k] - v) <= 1e-12 + 1e-9 * abs(v) for k, v in preset.items()):
            return choice
    return "keep"


def configure_optimization(*args, **kwargs):
    """Optimization configuration with 'press b to go back' navigation (opt-in).

    Thin wrapper over _configure_optimization_impl run through the back controller.
    """
    return _run_with_back(lambda: _configure_optimization_impl(*args, **kwargs))


def _configure_optimization_impl(current_settings: Optional[Dict[str, Any]] = None,
                          shared_mode: bool = False,
                          is_already_optimized: bool = False,
                          dimensionality: Optional[str] = None,
                          fixed_atoms_why: Optional[str] = None) -> Dict[str, Any]:
    """
    Get optimization calculation configuration from user.
    
    Args:
        current_settings: Current settings extracted from files (for CRYSTALOptToD12)
        shared_mode: If True, configuration will be used for multiple files
        is_already_optimized: If True, warn user that geometry is already optimized
        fixed_atoms_why: why the fixed atoms question is not asked for this deck (mace convert's
            one structure, NewCifToD12.deck_fixed_atoms_refusal), printed in its place; None asks it
        
    Returns:
        Dict containing optimization calculation settings
    """
    from .d12_constants import yes_no_prompt, get_user_input
    
    opt_config = {}
    
    # If geometry is already optimized (from CRYSTALOptToD12), warn user
    if is_already_optimized:
        print("\nWarning: The geometry is already optimized. Are you sure you want to run another optimization?")
        if not yes_no_prompt("Continue with geometry optimization?", "no"):
            # User decided not to optimize again - return SP config instead
            opt_config["calculation_type"] = "SP"
            return opt_config
    
    # The parent's OPTGEOM (as parsed from its deck) supplies every default
    # below, so a blank answer keeps what the parent had.
    parent = current_settings if isinstance(current_settings, dict) else {}

    # Get optimization type
    print("\nOptimization types:")
    # each line names what the type optimizes (OPT_TARGET)
    print(f"1. FULLOPTG - {OPT_TARGET['FULLOPTG']}")
    print(f"2. CELLONLY - {OPT_TARGET['CELLONLY']} (fixed atoms)")
    print(f"3. ATOMONLY - {OPT_TARGET['ATOMONLY']} (fixed cell)")
    print(f"4. ITATOCEL - {OPT_TARGET['ITATOCEL']} (atoms-cell-atoms-cell)")
    print(f"5. CVOLOPT - {OPT_TARGET['CVOLOPT']}")
    print(f"6. INTREDUN - {OPT_TARGET['INTREDUN']}")

    parent_type = parent.get("type") or parent.get("optimization_type")
    type_default = next((k for k, v in OPT_TYPES.items() if v == parent_type), "1")
    if parent.get("cvolopt_type"):
        print(f"(The current settings add CVOLOPT, constant volume, to "
              f"{parent['cvolopt_type']}; it is kept while the type stays "
              f"{parent['cvolopt_type']}.)")
    opt_choice = get_user_input("Select optimization type", OPT_TYPES, type_default, listed=True)
    opt_config["type"] = OPT_TYPES[opt_choice]
    # The parent's CVOLOPT modifier stays with its type (written only while
    # the type is unchanged).
    if parent.get("cvolopt_type"):
        opt_config["cvolopt_type"] = parent["cvolopt_type"]
    
    # Optimization convergence settings
    print("\n" + "="*60)
    print("OPTIMIZATION CONVERGENCE SETTINGS")
    print("="*60)
    
    print("\nConvergence tolerances control when the optimization stops:")
    print("  TOLDEG: RMS of the gradient (forces)")
    print("  TOLDEX: RMS of the displacement")
    print("  TOLDEE: Energy change between cycles")
    print("  MAXCYCLE: Maximum optimization steps")
    
    print("\nChoose convergence level:")
    print(f"0. Loose - {describe_opt_preset('0')}")
    print("   3x looser gradient/displacement than Standard: faster, for screening and pre-optimization")
    print(f"\n1. Standard - {describe_opt_preset('1')}")
    print("   Suitable for most calculations, good balance of accuracy and speed")
    print(f"\n2. Tight - {describe_opt_preset('2')}")
    print("   3x tighter gradient/displacement, tighter energy convergence")
    print(f"\n3. Very Tight - {describe_opt_preset('3')}")
    print("   10x tighter criteria for publication-quality structures")
    print("\n4. Custom - Set your own criteria")

    # Default to the parent's own level. A blank answer keeps the parent's
    # OPTGEOM values exactly (a MAXCYCLE of its own, and a tolerance it never
    # wrote stays unwritten); it used to reset every parent to Standard.
    # Parent values that match no preset are a choice of their own, after
    # Custom (the preset numbers stay the same).
    parent_level = _opt_preset_for(parent) if parent else None
    choices = ["0", "1", "2", "3", "4"]
    if parent_level is None:
        shown_default = "1"
    elif parent_level == "keep":
        choices.append("5")
        print(f"\n5. {KEEP_PARENT_OPTION} - {describe_opt_values(parent)}")
        print("   The parent's own OPTGEOM criteria, unchanged")
        shown_default = "5"
    else:
        shown_default = f"{parent_level} (current)"
    while True:
        conv_choice = _nav_read(f"\nSelect convergence level [0-{choices[-1]}, default={shown_default}]: ",
                                valid_set=set(choices)).strip()
        if conv_choice == "" or conv_choice in choices:
            break
        # Anything else used to fall through to Custom.
        _note_refused()      # kept as refused with no terminal: the run writes nothing
        print(f"Please enter {', '.join(choices[:-1])} or {choices[-1]}.")
    if not conv_choice or conv_choice == "5":
        conv_choice = "keep" if parent_level is not None else "1"

    if conv_choice == "keep":
        for key in ("maxcycle", "toldeg", "toldex", "toldee"):
            value = _opt_value(parent, key)
            if value is not None:
                opt_config[key] = value
        print("Keeping the current optimization convergence settings")
    elif conv_choice in OPT_CONVERGENCE_PRESETS:
        name = OPT_CONVERGENCE_PRESETS[conv_choice]["name"]
        opt_config["convergence"] = name
        opt_config.update(opt_convergence(conv_choice))
        print(f"Using {name.lower()} convergence")
    else:
        opt_config["convergence"] = "Custom"
        print("\nCustom convergence criteria:")

        # Get custom tolerances (back-aware, crash-safe readers). The parent's
        # values are the defaults where it has them, Standard elsewhere.
        standard = opt_convergence("1")
        d_toldeg = _opt_value(parent, "toldeg") or standard["toldeg"]
        d_toldex = _opt_value(parent, "toldex") or standard["toldex"]
        d_toldee = _opt_value(parent, "toldee") or standard["toldee"]
        d_maxcycle = _opt_value(parent, "maxcycle") or standard["maxcycle"]
        opt_config["toldeg"] = _nav_float(f"Enter TOLDEG (RMS of gradient) [{d_toldeg}]: ", default=d_toldeg)
        opt_config["toldex"] = _nav_float(f"Enter TOLDEX (RMS of displacement) [{d_toldex}]: ", default=d_toldex)
        opt_config["toldee"] = _nav_int(f"Enter TOLDEE (energy difference exponent) [{d_toldee}]: ", default=d_toldee)
        opt_config["maxcycle"] = _nav_int(f"Enter MAXCYCLE (max optimization steps) [{d_maxcycle}]: ", default=d_maxcycle)
        
        print(f"Using custom convergence: TOLDEG={opt_config['toldeg']}, TOLDEX={opt_config['toldex']}, TOLDEE={opt_config['toldee']}, MAXCYCLE={opt_config['maxcycle']}")
    
    # PREOPT is not a valid CRYSTAL keyword - removed
    
    # Ask about MAXTRADIUS. The parent's value is the default: answering
    # blank used to drop a MAXTRADIUS the parent had.
    parent_maxtradius = _opt_value(parent, "maxtradius")
    use_maxtradius = yes_no_prompt(
        "\nSet maximum step size (MAXTRADIUS) for geometry optimization?",
        "yes" if parent_maxtradius else "no"
    )
    
    if use_maxtradius:
        d_maxtradius = parent_maxtradius or 0.25
        opt_config["maxtradius"] = _nav_float(
            f"Enter MAXTRADIUS (max displacement, default {d_maxtradius}): ", default=d_maxtradius)
    else:
        # "No" is recorded, not just left out: saved options are laid over the
        # parent's OPTGEOM when reused (--config-file), and a missing key
        # brought the parent's MAXTRADIUS back.
        opt_config["maxtradius"] = None

    ask_target_pressure(opt_config, dimensionality, parent)

    # Fixed atoms: a parent's FRAGMENT/ATOMFREE records are kept with it (ask_fixed_atoms)
    kept = _opt_value(parent, "kept_records") or []
    if kept:        # decision M6 on this route too: the writer keeps them while the type is the parent's
        opt_config["kept_records"] = list(kept)
        opt_config["kept_records_type"] = _opt_value(parent, "kept_records_type")
    ask_fixed_atoms(opt_config, dimensionality, parent, fixed_atoms_why)

    return opt_config


def ask_target_pressure(opt_config: Dict[str, Any], dimensionality: Optional[str] = None,
                        parent: Optional[Dict[str, Any]] = None) -> None:
    """The target pressure question of an optimization (``opt_config["type"]``), recorded in ``opt_config``.

    An external hydrostatic pressure (EXTPRESS, manual p. 207), for the types that move the
    cell, as QE's target pressure: one value in GPa, 0 = none (QE's press default). The
    parent's pressure is the default; 0 over a parent's pressure is recorded (None), so a
    parent without one writes the deck and the options it wrote before. Asked for 3D only
    (dimensionality "CRYSTAL", or None when the caller does not know it): CRYSTAL23 stops
    on it otherwise ("EXTPRESS **** ONLY POSSIBLE IN 3 DIMENSIONS"). Not asked under a kept
    CVOLOPT (constant volume, ``opt_config["cvolopt_type"]``), which the writer keeps instead of the pressure.
    """
    from .d12_constants import EXTPRESS_OPT_TYPES
    parent = parent if isinstance(parent, dict) else {}
    if (opt_config.get("type") in EXTPRESS_OPT_TYPES and dimensionality in (None, "CRYSTAL")
            and opt_config.get("cvolopt_type") != opt_config.get("type")):
        parent_pressure = _opt_value(parent, "external_pressure")
        parent_gpa = (parent_pressure or {}).get("pressure") if isinstance(parent_pressure, dict) else None
        d_gpa = parent_gpa if parent_gpa is not None else 0
        gpa = _nav_float(f"\nTarget pressure (GPa, 0 = none) [{d_gpa:g}]: ", default=d_gpa)
        if parent_gpa is not None and gpa == parent_gpa:
            opt_config["external_pressure"] = dict(parent_pressure)
        elif gpa:
            opt_config["external_pressure"] = {"pressure": gpa}
        elif parent_gpa is not None:
            opt_config["external_pressure"] = None


def ask_fixed_atoms(opt_config: Dict[str, Any], dimensionality: Optional[str] = None,
                    parent: Optional[Dict[str, Any]] = None, why: Optional[str] = None) -> None:
    """The fixed atoms question of an optimization (``opt_config["type"]``), recorded in ``opt_config``.

    Fixed atoms (CRY-KW1, round 74 K1), QE's fixed_atoms: 1-based numbers of the deck's atoms,
    written as FRAGMENT with the atoms free to move (manual p. 205), for the types the dev-node
    runs passed (FIXED_ATOMS_OPT_TYPES). A parent's FRAGMENT/ATOMFREE records are the default
    (Enter keeps them as written); no answer over no parent records records nothing. ``why``: why the
    question is not asked for this deck (mace convert's one structure, NewCifToD12.deck_fixed_atoms_refusal),
    printed in its place.
    """
    from .d12_constants import yes_no_prompt
    from .d12_constants import FIXED_ATOMS_HELP, fixed_atoms_refusal, parse_atom_numbers
    parent = parent if isinstance(parent, dict) else {}
    kept = _opt_value(parent, "kept_records") or []
    if fixed_atoms_refusal(opt_config.get("type"), dimensionality) is None and why:
        # mace convert's one structure in a layer or rod group MACE cannot number before the run
        print(f"\nFixed atoms (FRAGMENT) are not asked: {why}")
    elif fixed_atoms_refusal(opt_config.get("type"), dimensionality) is None:
        parent_fragment = (any(str(r).strip().upper() in ("FRAGMENT", "ATOMFREE") for r in kept)
                           and _opt_value(parent, "kept_records_type") == opt_config.get("type"))
        if yes_no_prompt("\nKeep some atoms fixed (FRAGMENT)?", "yes" if parent_fragment else "no"):
            hint = "; Enter = the parent's FRAGMENT" if parent_fragment else ""
            invalid = 0
            while True:
                text = _nav_read(f"Fixed atoms ({FIXED_ATOMS_HELP}{hint}): ").strip()
                if not text and parent_fragment:
                    break
                fixed = parse_atom_numbers(text)
                if fixed:
                    opt_config["fixed_atoms"] = fixed
                    break
                invalid += 1
                from .d12_constants import stop_if_out_of_step
                stop_if_out_of_step(invalid, "Fixed atoms", FIXED_ATOMS_HELP)
                print(f"Please enter {FIXED_ATOMS_HELP}")
        elif parent_fragment:
            opt_config["fixed_atoms"] = []          # the parent's FRAGMENT dropped


def get_optimization_configuration(current_settings: Optional[Dict[str, Any]] = None,
                                 shared_mode: bool = False,
                                 is_already_optimized: bool = False) -> Dict[str, Any]:
    """Legacy function name for compatibility"""
    return configure_optimization(current_settings, shared_mode, is_already_optimized)


def write_optimization_calculation(f, calc_settings: Dict[str, Any]):
    """
    Write optimization calculation section to D12 file.
    
    Args:
        f: File handle
        calc_settings: Dictionary containing all calculation settings
    """
    opt_type = calc_settings.get("optimization_type", "FULLOPTG")
    opt_settings = calc_settings.get("optimization_settings", DEFAULT_OPT_SETTINGS)
    
    write_optimization_section(f, opt_type, opt_settings)


def _has_opt_key(optimization_settings, keyword):
    """True when OPTGEOM ``keyword`` is set, under either key spelling."""
    return any(optimization_settings.get(k) is not None
               for k in (keyword, keyword.lower()))


def write_optimization_section(f, optimization_type, optimization_settings,
                               fill_missing_tolerances=True):
    """Write the optimization section of the D12 file

    With ``fill_missing_tolerances=False`` a TOLDEG/TOLDEX/TOLDEE absent from
    ``optimization_settings`` is left out, so CRYSTAL applies its own default,
    as it did for the parent deck the settings were read from. The default
    (True) writes the Standard preset's values for the ones missing.
    """
    from .d12_constants import (format_crystal_float, DEFAULT_OPT_SETTINGS, EXTPRESS_OPT_TYPES, extpress_text,
                                without_fragment_records)
    standard = opt_convergence("1")
    
    print("OPTGEOM", file=f)
    
    # PREOPT is not a valid CRYSTAL keyword - removed
    
    # Ensure optimization_settings is a dictionary
    if not isinstance(optimization_settings, dict):
        print(f"Warning: optimization_settings is not a dictionary (type: {type(optimization_settings)}), using defaults")
        optimization_settings = DEFAULT_OPT_SETTINGS
    
    # For backwards compatibility, check both old and new field names
    opt_type = optimization_type
    if "type" in optimization_settings:
        opt_type = optimization_settings["type"]
    
    print(opt_type, file=f)
    # The parent's CVOLOPT modifier (constant volume, manual sec. 7.3), kept
    # with the type it modified. A different type is a different request.
    if optimization_settings.get("cvolopt_type") == opt_type and opt_type != "CVOLOPT":
        print("CVOLOPT", file=f)

    # Note: TIGHTOPT is not a valid CRYSTAL keyword
    # We achieve tight optimization by using tight tolerance values
    
    # Always write MAXCYCLE
    maxcycle = optimization_settings.get("maxcycle") or optimization_settings.get("MAXCYCLE", standard["maxcycle"])
    print("MAXCYCLE", file=f)
    print(maxcycle, file=f)
    
    # Write tolerances
    toldeg = optimization_settings.get("toldeg") or optimization_settings.get("TOLDEG", standard["toldeg"])
    if fill_missing_tolerances or _has_opt_key(optimization_settings, "TOLDEG"):
        print("TOLDEG", file=f)
        # TOLDEG should not use scientific notation
        if toldeg < 0.0001:
            print(f"{toldeg:.6f}".rstrip('0').rstrip('.'), file=f)
        else:
            print(format_crystal_float(toldeg), file=f)
    
    toldex = optimization_settings.get("toldex") or optimization_settings.get("TOLDEX", standard["toldex"])
    if fill_missing_tolerances or _has_opt_key(optimization_settings, "TOLDEX"):
        print("TOLDEX", file=f)
        # TOLDEX should not use scientific notation
        if toldex < 0.0001:
            print(f"{toldex:.6f}".rstrip('0').rstrip('.'), file=f)
        else:
            print(format_crystal_float(toldex), file=f)
    
    toldee = optimization_settings.get("toldee") or optimization_settings.get("TOLDEE", standard["toldee"])
    if fill_missing_tolerances or _has_opt_key(optimization_settings, "TOLDEE"):
        print("TOLDEE", file=f)
        print(toldee, file=f)
    
    # Add MAXTRADIUS if specified
    maxtradius = optimization_settings.get("maxtradius") or optimization_settings.get("MAXTRADIUS")
    if maxtradius:
        print("MAXTRADIUS", file=f)
        print(format_crystal_float(maxtradius), file=f)

    # EXTPRESS (manual p. 207, "within the OPTGEOM block"; pres in hartree/bohr³), set in GPa,
    # for the types that move the cell and not under the CVOLOPT modifier (a constant volume)
    pressure = optimization_settings.get("external_pressure")
    if (isinstance(pressure, dict) and pressure.get("pressure") is not None and opt_type in EXTPRESS_OPT_TYPES
            and optimization_settings.get("cvolopt_type") != opt_type):
        print("EXTPRESS", file=f)
        print(extpress_text(pressure), file=f)

    # Fixed atoms (CRY-KW1, round 74 K1): FRAGMENT, NL, the labels of the atoms free to move in
    # CRYSTAL's full atom list (manual p. 205), computed by the deck's writer from fixed_atoms
    # (d12_constants.fragment_labels); no KEEPSYMM, so the fixed atoms stay fixed (p. 388)
    labels = optimization_settings.get("fragment_labels")
    if labels:
        print("FRAGMENT", file=f)
        print(len(labels), file=f)
        print(" ".join(str(n) for n in labels), file=f)

    # A parent's FRAGMENT/ATOMFREE and FIXCOOR records (CRY-KW1, decision M6; d12_input_parser),
    # written as the parent wrote them while the optimization type is still the parent's; its
    # FRAGMENT/ATOMFREE records give way to fixed atoms set for this deck (an empty list: dropped)
    kept = optimization_settings.get("kept_records")
    if kept and optimization_settings.get("kept_records_type") == opt_type:
        if labels or optimization_settings.get("fixed_atoms") == []:
            kept = without_fragment_records(kept)
        for record in kept:
            print(record, file=f)

    print("ENDOPT", file=f)


# Expose the real questionnaire signature/docstring through the back-controller
# wrappers (which take *args/**kwargs). update_wrapper sets __wrapped__ so
# inspect.signature/help resolve to the _impl, while the curated `assigned` keeps
# the public __name__ (we deliberately do NOT copy the private _impl name).
functools.update_wrapper(configure_single_point, _configure_single_point_impl,
                         assigned=("__doc__", "__annotations__"), updated=())
functools.update_wrapper(configure_optimization, _configure_optimization_impl,
                         assigned=("__doc__", "__annotations__"), updated=())