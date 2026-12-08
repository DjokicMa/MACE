#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Frequency Calculation Configuration Module for CRYSTAL23
--------------------------------------------------------
This module handles all frequency calculation configurations including:
- FREQCALC (harmonic frequencies)
- ANHARM (anharmonic X-H stretching)
- ANHAPES (anharmonic potential energy surface)
- VSCF/VCI (vibrational SCF/CI)

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group

This is part of the refactored D12 creation system where calculation-specific
logic is separated into dedicated modules for better maintainability.
"""

from typing import Dict, Any, Tuple, Optional, List
import contextlib
import copy
import functools
import os
import sys
import tempfile
from pathlib import Path

# Opt-in "press b to go back" navigation + crash-safe back-aware readers
# (fall back to plain input() behavior if menu_nav is unavailable).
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


#: said under the NUMDERIV menu: Enter without a parent's value sets nothing, and the deck's writer decides
NUMDERIV_ENTER = "Enter: 0, or 2 for a molecule written in its point group (type 0 for no keyword there)"


def _ask_numderiv(freq_settings, parent_numderiv):
    """The NUMDERIV question. A typed 0 is None (no keyword), 1 or 2 the value. Enter keeps a FREQ parent's
    value; without one it sets nothing, so the deck gets CRYSTAL's default, or 2 when it is a molecule
    written in its point group (point_group_derivative)."""
    kept = str(parent_numderiv) if parent_numderiv in (1, 2) else None
    while True:
        answer = _nav_read(f"Select method (0-2) [{kept or '0'}]: ", valid_set={"_choice_"}).strip() or kept
        if answer in (None, "0", "1", "2"):
            break
        _note_refused()      # kept as refused with no terminal: the run writes nothing
        print("Please enter one of: 0, 1, 2.")
    freq_settings.pop("numderiv", None)
    if answer == "0":
        freq_settings["numderiv"] = None  # Signal to skip NUMDERIV keyword
    elif answer is not None:
        freq_settings["numderiv"] = int(answer)


def _read_choice(prompt, choices, default):
    """Read one of the numbered menu answers in ``choices``; ask again on
    anything else. A blank answer gives ``default``."""
    while True:
        answer = _nav_read(prompt, valid_set={"_choice_"}).strip() or default
        if answer in choices:
            return answer
        _note_refused()      # kept as refused with no terminal: the run writes nothing
        print(f"Please enter one of: {', '.join(choices)}.")




try:
    from mace.codes.crystal.d3.d3_kpoints import (get_band_path_from_symmetry, get_kpoint_coordinates_from_labels,
                           extract_and_process_shrink, scale_kpoint_segments, get_seekpath_labels,
                           get_seekpath_full_kpath, get_literature_kpath_vectors, validate_kpoint_labels_for_crystal23,
                           get_crystal_system_from_space_group, check_seekpath_path)
except ImportError:
    print("Warning: Could not import d3_kpoints module - some k-path features may be unavailable")
    check_seekpath_path = None
    get_band_path_from_symmetry = None
    get_kpoint_coordinates_from_labels = None
    extract_and_process_shrink = None
    scale_kpoint_segments = None
    get_seekpath_labels = None
    get_seekpath_full_kpath = None
    get_literature_kpath_vectors = None
    validate_kpoint_labels_for_crystal23 = None
    get_crystal_system_from_space_group = None


@contextlib.contextmanager
def _output_as_file(optimization_section: Optional[str]):
    """Yield a path for the SeeK-path helpers, which read a .out file.

    optimization_section is the parent's CRYSTAL output text (the parser's
    optimization_content), not a file name; it is written to a temporary
    file for the duration of the call.
    """
    if not optimization_section:
        yield None
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "parent.out")
        with open(path, "w") as f:
            f.write(optimization_section)
        yield path


# Default frequency settings
DEFAULT_FREQ_SETTINGS = {
    "TOLINTEG": "9 9 9 11 38",
    "TOLDEE": 11,
}

# Frequency calculation templates
FREQ_TEMPLATES = {
    "basic": {
        "mode": "GAMMA",
        "intensities": False,
        "raman": False,
    },
    "ir_spectrum": {
        "mode": "GAMMA",
        "intensities": True,
        "ir_method": "CPHF",
        "irspec": True,
        "spec_range": [0, 4000],
        "resolution": 16,
        "lorentz_width": 8,
    },
    "raman_spectrum": {
        "mode": "GAMMA",
        "intensities": True,
        "ir_method": "CPHF",
        "raman": True,
        "cphf_max_iter": 30,
        "cphf_tolerance": 6,
        "ramspec": True,
        "spec_range": [0, 4000],
        "resolution": 16,
        "lorentz_width": 8,
        "laser_wavelength": 532,
        "temperature": 298.15,
    },
    "ir_raman": {
        "mode": "GAMMA",
        "intensities": True,
        "ir_method": "CPHF",
        "raman": True,
        "cphf_max_iter": 30,
        "cphf_tolerance": 6,
        "irspec": True,
        "ramspec": True,
        "spec_range": [0, 4000],
        "resolution": 16,
        "lorentz_width": 8,
        "laser_wavelength": 532,
        "temperature": 298.15,
    },
    "thermodynamics": {
        "mode": "GAMMA",
        "intensities": False,
        "thermo": True,
        "temprange": (20, 0, 400),
    },
    "phonon_bands": {
        "mode": "DISPERSION",
        "dispersion": True,
        "scelphono": [2, 2, 2],
        "bands": {
            "shrink": 16,
            "npoints": 100,
            "path": "AUTO",
            "auto_path": True,
            "path_method": "labels",
            "format": "labels",
        },
    },
    "phonon_dos": {
        "mode": "DISPERSION",
        "dispersion": True,
        "scelphono": [2, 2, 2],
        "pdos": {
            "max_freq": 2000,
            "nbins": 200,
            "projected": True,
        },
    },
}


# FREQCALC settings that ask for IR/Raman intensities or spectra (the keys
# d12_parsers reads them into and the FREQ writer writes them from). A FREQ
# child keeps a FREQ parent's unless the user or a config names one.
INTENSITY_SETTINGS = frozenset({
    "intensities", "ir_method", "relocalize_wannier", "cphf_settings",
    "cphf_max_iter", "cphf_tolerance", "born_tensor_norm", "dielectric_tensor",
    "dielectric_constant", "raman", "ramanexp", "norenorm", "tensonly",
    "chi2tensor", "irspec", "ramspec", "minimal_ir", "minimal_raman",
    "spec_range", "spec_step", "spec_dampfac", "spec_angle", "spec_gaussian",
    "spec_refrind", "spec_dielfun", "spec_voigt", "raman_dampfac", "raman_voigt",
})


def freq_mode(freq_settings: dict) -> str:
    """GAMMA, or the phonon mode (DISPERSION, CUSTOM) a FREQCALC block runs in.

    A plan step names it as "mode"; a parsed deck has "dispersion" when its
    FREQCALC block has DISPERSION.
    """
    mode = str((freq_settings or {}).get("mode") or "").upper()
    if mode:
        return mode
    return "DISPERSION" if (freq_settings or {}).get("dispersion") else "GAMMA"


def has_intensity_settings(freq_settings: dict) -> bool:
    """Whether FREQCALC settings ask for IR/Raman intensities or spectra."""
    return any(v for k, v in (freq_settings or {}).items() if k in INTENSITY_SETTINGS)


def _kept_freq_summary(kept: dict) -> str:
    """The parent's FREQCALC settings in a few words, for the keep option."""
    parts = []
    if kept.get("intensities"):
        method = kept.get("ir_method")
        parts.append(f"IR intensities ({method})" if method else "IR intensities")
    if kept.get("raman"):
        parts.append("Raman activities")
    spectra = [name for key, name in (("irspec", "IRSPEC"), ("ramspec", "RAMSPEC"))
               if kept.get(key)]
    if spectra:
        parts.append("/".join(spectra))
    if kept.get("numderiv"):
        parts.append(f"NUMDERIV {kept['numderiv']}")
    if kept.get("dispersion"):
        parts.append("phonon dispersion")
    if kept.get("temprange"):
        parts.append("TEMPERAT")
    others = len(set(kept) - INTENSITY_SETTINGS
                 - {"numderiv", "dispersion", "temprange"})
    if others and not parts:
        parts.append(f"{others} setting{'s' if others > 1 else ''}")
    elif others:
        parts.append("...")
    return ", ".join(parts)


def get_advanced_frequency_settings(parent_numderiv=None, parent_freq=None, parent=None):
    """Get advanced frequency calculation settings from user.

    parent_numderiv: NUMDERIV of a parent FREQ deck, the default answer at
    the NUMDERIV prompt (None: no keyword).
    parent_freq: a FREQ parent's FREQCALC settings. When they ask for IR/Raman
    intensities or spectra, the template menu offers "0: Keep the parent's
    FREQCALC settings" as its default, so a FREQ child keeps them unless the
    user picks something else. A parent without them (NUMDERIV only, say)
    goes through the usual questions, its NUMDERIV the NUMDERIV default. RESTART is never kept: it
    restarts the parent's own run (manual sec. 8.2, p. 219).
    parent: the parent's settings (opt2d12's; its optimization_content, spacegroup and
    dimensionality), so the high-symmetry supercell question can say what "auto" gives.
    """
    from .d12_constants import yes_no_prompt, get_user_input
    
    freq_settings = {}
    kept = {k: v for k, v in (parent_freq or {}).items() if k != "restart"}
    if not has_intensity_settings(kept):
        kept = {}
    
    print("\n=== FREQUENCY CALCULATION SETTINGS ===")
    
    # First, ask if they want to use a template
    print("\nFrequency calculation templates:")
    if kept:
        print("0: Keep the parent's FREQCALC settings (default)")
        print(f"   - {_kept_freq_summary(kept)}")
    print("1: Basic frequencies only")
    print("   - Gamma point frequencies, no intensities")
    print("   - Use for: ZPE, thermal corrections, stability check")
    print("   - Time: ~1-3x optimization")
    print("2: IR spectrum")
    print("   - IR intensities + broadened spectrum")
    print("   - Use for: Molecular IR spectroscopy")
    print("   - Time: +20-50% over basic (method dependent)")
    print("3: Raman spectrum")
    print("   - Raman activities + broadened spectrum (CPHF)")
    print("   - Use for: Raman spectroscopy")
    print("   - Time: +100-200% over basic")
    print("4: IR + Raman spectra")
    print("   - Both IR and Raman with CPHF")
    print("   - Use for: Complete vibrational spectroscopy")
    print("   - Time: +100-200% over basic")
    print("5: Thermodynamic properties")
    print("   - Frequencies + thermal analysis at multiple T")
    print("   - Use for: Gibbs energy, entropy, heat capacity")
    print("   - Time: Similar to basic frequencies")
    print("6: Phonon band structure")
    print("   - Full phonon dispersion with supercell")
    print("   - Use for: Solid-state phonon properties")
    print("   - Time: ~4-20x optimization (supercell dependent)")
    print("7: Phonon density of states")
    print("   - Phonon DOS from supercell calculation")
    print("   - Use for: Thermal properties, phonon analysis")
    print("   - Time: ~4-20x optimization (supercell dependent)")
    print("8: Custom settings")
    print("   - Full control over all parameters")
    
    if kept:
        template_choice = _read_choice("Select template (0-8) [0]: ",
                                       ("0", "1", "2", "3", "4", "5", "6", "7", "8"), "0")
        if template_choice == "0":
            print("\nKeeping the parent's FREQCALC settings.")
            return dict(kept)
    else:
        template_choice = _read_choice("Select template (1-8) [1]: ", ("1", "2", "3", "4", "5", "6", "7", "8"), "1")
    
    template_map = {
        "1": "basic",
        "2": "ir_spectrum",
        "3": "raman_spectrum",
        "4": "ir_raman",
        "5": "thermodynamics",
        "6": "phonon_bands",
        "7": "phonon_dos",
    }
    
    if template_choice in template_map:
        # Use template as base
        template_name = template_map[template_choice]
        # A deep copy: the phonon templates' "bands" dict is filled in below
        # and by the writer, and must not carry over to the next run.
        freq_settings = copy.deepcopy(FREQ_TEMPLATES[template_name])
        
        print(f"\nUsing '{template_name}' template as base.")
        
        # Ask about NUMDERIV for all templates
        print("\nNumerical derivative method (NUMDERIV):")
        print("  0: No NUMDERIV keyword (use CRYSTAL default)")
        print("     Uses CRYSTAL's default difference quotient formula")
        print("  1: One displacement per atom (faster)")
        print("     Forward difference: (g(x+t)-g(x))/t where t=0.001 Å")
        print("  2: Two displacements per atom (more accurate)")
        print("     Central difference: (g(x+t)-g(x-t))/2t where t=0.001 Å")
        print(f"  {NUMDERIV_ENTER}")
        # NUMDERIV takes 1 or 2 (manual p.218); 0 writes no keyword.
        print()
        _ask_numderiv(freq_settings, parent_numderiv)
        
        # Allow customization based on template
        if template_choice == "1":  # Basic template
            # Ask about IR intensities for basic template
            calc_ir = yes_no_prompt("\nCalculate IR intensities?", "no")
            if calc_ir:
                freq_settings["intensities"] = True
                # Ask about IR method
                print("\nIR intensity calculation method:")
                print("1: Berry phase (INTPOL)")
                print("   - Best for: Periodic solids, semiconductors, insulators")
                print("   - Works well: Covalent materials, MOFs, zeolites, 2D materials")
                print("   - Limitations: Requires insulating state")
                print("   - Speed: Fast (+10-20% over base frequency)")
                print("   - Accuracy depends on k-point density")
                print("2: Wannier functions (INTLOC)")
                print("   - Best for: Molecular crystals, ionic solids")
                print("   - Works well: Systems with localized bonds/charges")
                print("   - Limitations: Requires insulating state, higher memory")
                print("   - Speed: Moderate (+20-30% over base frequency)")
                print("   - Can relocalize at each displaced geometry")
                print("3: CPHF/CPKS (INTCPHF - most accurate, default)")
                print("   - Best for: Any material (metals, semiconductors, insulators)")
                print("   - Works well: Small unit cells, high accuracy needed")
                print("   - Benefits: Analytical Born charges, enables Raman")
                print("   - Speed: Slowest (+50-100% over base frequency)")
                print("   - Memory: ~2x base requirement")
                print("\nNote: CPHF (3) is the default due to its broad applicability")
                print("      and highest accuracy for all material types")
                ir_method_choice = _read_choice("\nSelect method (1-3) [3]: ", ("1", "2", "3"), "3")
                ir_methods = {"1": "BERRY", "2": "WANNIER", "3": "CPHF"}
                freq_settings["ir_method"] = ir_methods[ir_method_choice]
        elif template_choice in ["2", "3", "4"]:
            # Spectral templates - clarify behavior and ask about spectrum plots
            print("\nSpectrum generation options:")
            print("Note: When using IR/Raman templates:")
            print("  - Intensities/activities are ALWAYS calculated")
            print("  - Spectrum plots are OPTIONAL")
            print("  - Spectrum generation adds <1% computational time")
            
            # Ask about minimal mode
            if template_choice in ["2", "4"]:  # IR or IR+Raman
                # For spectral templates, IR method is already needed
                if "ir_method" not in freq_settings:
                    # Ask about IR method
                    print("\nIR intensity calculation method:")
                    print("1: Berry phase (INTPOL)")
                    print("   - Best for: Periodic solids, semiconductors, insulators")
                    print("   - Works well: Covalent materials, MOFs, zeolites, 2D materials")
                    print("   - Limitations: Requires insulating state")
                    print("   - Speed: Fast (+10-20% over base frequency)")
                    print("   - Accuracy depends on k-point density")
                    print("2: Wannier functions (INTLOC)")
                    print("   - Best for: Molecular crystals, ionic solids")
                    print("   - Works well: Systems with localized bonds/charges")
                    print("   - Limitations: Requires insulating state, higher memory")
                    print("   - Speed: Moderate (+20-30% over base frequency)")
                    print("   - Can relocalize at each displaced geometry")
                    print("3: CPHF/CPKS (INTCPHF - most accurate, default)")
                    print("   - Best for: Any material (metals, semiconductors, insulators)")
                    print("   - Works well: Small unit cells, high accuracy needed")
                    print("   - Benefits: Analytical Born charges, enables Raman")
                    print("   - Speed: Slowest (+50-100% over base frequency)")
                    print("   - Memory: ~2x base requirement")
                    print("\nNote: CPHF (3) is the default due to its broad applicability")
                    print("      and highest accuracy for all material types")
                    ir_method_choice = _read_choice("\nSelect method (1-3) [3]: ", ("1", "2", "3"), "3")
                    ir_methods = {"1": "BERRY", "2": "WANNIER", "3": "CPHF"}
                    freq_settings["ir_method"] = ir_methods[ir_method_choice]
                
                generate_ir_plot = yes_no_prompt("\nGenerate IR spectrum plot?", "yes")
                if not generate_ir_plot:
                    freq_settings["minimal_ir"] = True
                    freq_settings["irspec"] = False
                    
            if template_choice in ["3", "4"]:  # Raman or IR+Raman
                generate_raman_plot = yes_no_prompt("\nGenerate Raman spectrum plot?", "yes")
                if not generate_raman_plot:
                    freq_settings["minimal_raman"] = True
                    freq_settings["ramspec"] = False
            
            # Ask about spectral range only if not minimal
            if not (freq_settings.get("minimal_ir", False) and freq_settings.get("minimal_raman", False)):
                print("\nSpectral range settings:")
                custom_range = yes_no_prompt("Customize spectral range?", "no")
                if custom_range:
                    min_freq = _nav_float("Minimum frequency (cm⁻¹) [0]: ", default=0)
                    max_freq = _nav_float("Maximum frequency (cm⁻¹) [4000]: ", default=4000)
                    freq_settings["spec_range"] = [min_freq, max_freq]
                
        elif template_choice == "5":
            # Thermodynamics - ask about temperature range
            print("\nThermodynamic settings:")
            print("Temperature range for thermal analysis:")
            print("  Default: 20 points from 0 K to 400 K")
            custom_temp = yes_no_prompt("\nCustomize temperature range?", "no")
            if custom_temp:
                n_temps = _nav_int("Number of temperature points [20]: ", default=20)
                t_min = _nav_float("Minimum temperature (K) [0]: ", default=0)
                t_max = _nav_float("Maximum temperature (K) [400]: ", default=400)
                freq_settings["temprange"] = (n_temps, t_min, t_max)
            else:
                print("Using default: 20 points from 0 K to 400 K")
        
        elif template_choice == "6":
            # Phonon bands - ask about path configuration
            print("\nPhonon band structure settings:")
            
            # Supercell configuration
            print("\nSupercell size (for phonon calculations):")
            print("  - Larger supercells give more accurate dispersion")
            print("  - Cost scales as (N₁×N₂×N₃)³")
            custom_supercell = yes_no_prompt("Customize supercell size?", "no")
            if custom_supercell:
                n1 = _nav_int("Supercell N₁ [2]: ", default=2)
                n2 = _nav_int("Supercell N₂ [2]: ", default=2)
                n3 = _nav_int("Supercell N₃ [2]: ", default=2)
                freq_settings["scelphono"] = [n1, n2, n3]
            
            # Band path configuration - Enhanced like electronic bands
            print("\nBand path definition:")
            print("1: Automatic - Use standard path based on crystal symmetry")
            print("2: Template selection - Choose from common band paths")
            print("3: Custom labels - Specify path using labels (G, X, M, etc.)")
            print("4: Fractional coordinates - Specify path using k-point vectors")
            path_choice = _nav_read("Select method (1-4) [1]: ", valid_set={"_choice_"}).strip() or "1"
            
            if path_choice == "1":
                # Automatic path with format options
                freq_settings["bands"]["auto_path"] = True
                
                print("\nAutomatic path format:")
                print("1: High-symmetry labels (CRYSTAL-compatible subset)")
                print("2: K-point vectors (fractional coordinates)")
                print("3: Literature path with vectors (comprehensive)")
                print("4: SeeK-path full paths (extended Bravais lattice notation)")
                format_choice = _nav_read("Select format (1-4) [1]: ", valid_set={"_choice_"}).strip() or "1"
                
                if format_choice == "1":
                    freq_settings["bands"]["path_method"] = "labels"
                    freq_settings["bands"]["shrink"] = 0  # Use labels mode
                    freq_settings["bands"]["format"] = "labels"
                    print("\n✓ Will use automatic path with high-symmetry labels (G, X, M, etc.)")
                elif format_choice == "2":
                    freq_settings["bands"]["path_method"] = "coordinates"
                    freq_settings["bands"]["path"] = "auto"  # Trigger auto-detection
                    freq_settings["bands"]["format"] = "vectors"
                    print("\n✓ Will use automatic path with k-point vectors")
                elif format_choice == "3":
                    freq_settings["bands"]["path_method"] = "coordinates"
                    freq_settings["bands"]["path"] = "auto"  # Trigger auto-detection
                    freq_settings["bands"]["literature_path"] = True
                    freq_settings["bands"]["format"] = "literature"
                    print("\n✓ Will use comprehensive literature k-path (Setyawan & Curtarolo 2010)")
                else:
                    freq_settings["bands"]["path_method"] = "coordinates"
                    freq_settings["bands"]["path"] = "auto"  # Trigger auto-detection
                    freq_settings["bands"]["seekpath_full"] = True
                    freq_settings["bands"]["format"] = "seekpath"
                    print("\n✓ Will use SeeK-path full k-path with extended Bravais lattice notation")
                    
            elif path_choice == "2":
                # Template selection
                print("\nSelect crystal system:")
                print("1: Cubic")
                print("2: Hexagonal")
                print("3: Tetragonal")
                print("4: Orthorhombic")
                print("5: Monoclinic")
                print("6: Triclinic")
                
                system_choice = _read_choice("Select system (1-6) [1]: ", ("1", "2", "3", "4", "5", "6"), "1")
                
                if system_choice == "1":
                    print("\nCubic templates:")
                    print("1: Simple cubic (sc)")
                    print("2: Face-centered cubic (fcc)")
                    print("3: Body-centered cubic (bcc)")
                    template_idx = _read_choice("Select template (1-3) [1]: ", ("1", "2", "3"), "1")
                    template_map = {"1": "cubic_simple", "2": "cubic_fc", "3": "cubic_bc"}
                    template_name = template_map.get(template_idx, "cubic_simple")
                elif system_choice == "2":
                    template_name = "hexagonal"
                elif system_choice == "3":
                    print("\nTetragonal templates:")
                    print("1: Simple tetragonal")
                    print("2: Body-centered tetragonal")
                    template_idx = _read_choice("Select template (1-2) [1]: ", ("1", "2"), "1")
                    template_map = {"1": "tetragonal_simple", "2": "tetragonal_bc"}
                    template_name = template_map.get(template_idx, "tetragonal_simple")
                elif system_choice == "4":
                    print("\nOrthorhombic templates:")
                    print("1: Simple orthorhombic")
                    print("2: Base-centered orthorhombic (ab)")
                    print("3: Base-centered orthorhombic (bc)")
                    print("4: Face-centered orthorhombic")
                    template_idx = _read_choice("Select template (1-4) [1]: ", ("1", "2", "3", "4"), "1")
                    template_map = {"1": "orthorhombic_simple", "2": "orthorhombic_ab", 
                                  "3": "orthorhombic_bc", "4": "orthorhombic_fc"}
                    template_name = template_map.get(template_idx, "orthorhombic_simple")
                elif system_choice == "5":
                    print("\nMonoclinic templates:")
                    print("1: Simple monoclinic")
                    print("2: Base-centered monoclinic")
                    template_idx = _read_choice("Select template (1-2) [1]: ", ("1", "2"), "1")
                    template_map = {"1": "monoclinic_simple", "2": "monoclinic_ac"}
                    template_name = template_map.get(template_idx, "monoclinic_simple")
                else:
                    template_name = "triclinic"
                
                # Import BAND_PATHS from d3_kpoints
                import sys
                from pathlib import Path

                try:
                    from mace.codes.crystal.d3.d3_kpoints import BAND_PATHS
                    if template_name in BAND_PATHS:
                        path_labels = BAND_PATHS[template_name]
                        # Convert to segment format
                        path = []
                        for i in range(len(path_labels) - 1):
                            path.append(f"{path_labels[i]} {path_labels[i+1]}")
                        freq_settings["bands"]["path"] = path
                        freq_settings["bands"]["shrink"] = 0  # Labels mode
                        freq_settings["bands"]["template"] = template_name
                        freq_settings["bands"]["kpath_source"] = "template"
                        print(f"\n✓ Using {template_name} template path")
                    else:
                        print(f"\nTemplate {template_name} not found, using default")
                        freq_settings["bands"]["path"] = ["G X", "X M", "M G"]
                        freq_settings["bands"]["shrink"] = 0
                except ImportError:
                    print("\nCould not import templates, using default path")
                    freq_settings["bands"]["path"] = ["G X", "X M", "M G"]
                    freq_settings["bands"]["shrink"] = 0
                    
            elif path_choice == "3":
                # Custom labels
                freq_settings["bands"]["shrink"] = 0  # Use labels mode
                freq_settings["bands"]["kpath_source"] = "manual"
                
                # Display CRYSTAL-supported labels for the crystal system
                print("\nCRYSTAL-supported k-point labels:")
                print("=" * 60)
                print("  G: Γ (0, 0, 0) - Available in all systems")
                print("  Common labels by crystal system:")
                print("  - Cubic: M, R, X (P); X, L, W (F); H, P, N (I)")
                print("  - Hexagonal: M, K, A, L, H")
                print("  - Tetragonal: M, R, A, X, Z (P); M, P, X (I)")
                print("  - Orthorhombic: S, T, U, R, X, Y, Z")
                print("  - Monoclinic: A, B, C, D, E, Y, Z")
                print("  - Triclinic: (Use default labels)")
                print("=" * 60)
                
                print("\nEnter band path as space-separated labels (e.g., G X M G):")
                print("Note: Use G for Gamma point. Labels are case-sensitive.")
                print("      Use | for discontinuous paths (e.g., G X M G | R X)")
                print("      This creates separate segments without connecting G to R.")
                path_str = input("Path: ").strip()
                labels = path_str.split() if path_str else ["G", "X", "M", "G"]
                
                # Convert to segments - handle discontinuous paths correctly
                path = []
                current_segment = []
                
                for label in labels:
                    if label == "|":
                        # End current continuous segment
                        if len(current_segment) >= 2:
                            # Create segments from consecutive points
                            for i in range(len(current_segment) - 1):
                                path.append(f"{current_segment[i]} {current_segment[i+1]}")
                        current_segment = []
                    else:
                        current_segment.append(label)
                
                # Handle final segment
                if len(current_segment) >= 2:
                    for i in range(len(current_segment) - 1):
                        path.append(f"{current_segment[i]} {current_segment[i+1]}")
                
                freq_settings["bands"]["path"] = path
                # Create display string with | markers preserved
                display_path = []
                for label in labels:
                    if label == "|":
                        display_path.append("|")
                    else:
                        display_path.append(label)
                print(f"\n✓ Custom path set: {' '.join(display_path)}")
                
            else:
                # Manual k-point entry with mixed mode option
                freq_settings["bands"]["kpath_source"] = "fractional"
                use_mixed = yes_no_prompt("\nUse mixed label/coordinate segments?", "no")
                
                if use_mixed:
                    # Mixed path - each segment can be labels or coordinates
                    n_segments = _nav_int("Number of path segments: ")
                    path = []
                    freq_settings["bands"]["shrink"] = 16  # Default, will be adjusted
                    
                    for i in range(n_segments):
                        print(f"\nSegment {i+1}:")
                        print("1: Use high-symmetry labels (e.g., G X)")
                        print("2: Use fractional coordinates")
                        seg_type = _nav_read("Select type (1-2) [1]: ", valid_set={"_choice_"}).strip() or "1"
                        
                        if seg_type == "1":
                            segment = input("Enter label pair (e.g., 'G X'): ").strip().upper()
                            if len(segment.split()) == 2:
                                path.append(segment)
                                freq_settings["bands"]["shrink"] = 0  # Force labels mode
                            else:
                                _note_refused()      # kept as refused with no terminal: the run writes nothing
                                print("Invalid format, using 'G X'")
                                path.append("G X")
                        else:
                            print("Enter fractional coordinates:")
                            start_coords = [float(x) for x in input("Start point (3 values): ").split()]
                            end_coords = [float(x) for x in input("End point (3 values): ").split()]
                            path.append([start_coords, end_coords])
                    
                    freq_settings["bands"]["path"] = path
                    freq_settings["bands"]["mixed_path"] = True
                else:
                    # All coordinates
                    n_segments = _nav_int("Number of path segments: ")
                    path = []
                    print("\nEnter fractional coordinates for each segment:")
                    for i in range(n_segments):
                        print(f"\nSegment {i+1}:")
                        start_coords = [float(x) for x in input("Start point (3 values): ").split()]
                        end_coords = [float(x) for x in input("End point (3 values): ").split()]
                        path.append([start_coords, end_coords])
                    freq_settings["bands"]["path"] = path
            
            # K-point density (for non-label modes)
            if freq_settings["bands"].get("shrink", 16) != 0:
                custom_kpoints = yes_no_prompt("\nCustomize k-point density?", "no")
                if custom_kpoints:
                    shrink = _nav_int("Shrink factor for k-points [16]: ", default=16)
                    npoints = _nav_int("Points per band segment [100]: ", default=100)
                    freq_settings["bands"]["shrink"] = shrink
                    freq_settings["bands"]["npoints"] = npoints
        
        elif template_choice == "7":
            # Phonon DOS - first ask about DOS type
            print("\nPhonon DOS settings:")
            
            # DOS type selection
            print("\nSelect DOS calculation type:")
            print("1: PDOS - Phonon density of states")
            print("   Standard phonon DOS calculation")
            print("   Can be atom-projected for partial DOS analysis")
            print("\n2: INS - Inelastic neutron scattering spectrum")
            print("   Neutron-weighted phonon DOS")
            print("   For comparison with INS experiments")
            
            dos_type = _nav_read("\nSelect type (1-2) [1]: ", valid_set={"_choice_"}).strip() or "1"
            
            if dos_type == "2":
                # INS specific settings
                print("\nINS neutron weighting:")
                print("0: Coherent cross-section only")
                print("1: Incoherent cross-section only")
                print("2: Coherent + Incoherent cross-section")
                neutron_type = _nav_int("Select neutron weighting (0-2) [2]: ", default=2)
                
                # Supercell configuration
                print("\nSupercell size (for phonon calculations):")
                print("  - Larger supercells give more accurate spectra")
                print("  - Cost scales as (N₁×N₂×N₃)³")
                custom_supercell = yes_no_prompt("Customize supercell size?", "no")
                if custom_supercell:
                    n1 = _nav_int("Supercell N₁ [2]: ", default=2)
                    n2 = _nav_int("Supercell N₂ [2]: ", default=2)
                    n3 = _nav_int("Supercell N₃ [2]: ", default=2)
                    freq_settings["scelphono"] = [n1, n2, n3]
                
                # INS parameters
                print("\nINS spectrum parameters:")
                max_freq = _nav_float("Maximum frequency for INS (cm⁻¹) [3000]: ", default=3000)
                n_bins = _nav_int("Number of spectrum bins [300]: ", default=300)
                
                freq_settings["ins"] = {
                    "max_freq": max_freq,
                    "nbins": n_bins,
                    "neutron_type": neutron_type
                }
            else:
                # PDOS settings
                # Supercell configuration
                print("\nSupercell size (for phonon calculations):")
                print("  - Larger supercells give more accurate DOS")
                print("  - Cost scales as (N₁×N₂×N₃)³")
                custom_supercell = yes_no_prompt("Customize supercell size?", "no")
                if custom_supercell:
                    n1 = _nav_int("Supercell N₁ [2]: ", default=2)
                    n2 = _nav_int("Supercell N₂ [2]: ", default=2)
                    n3 = _nav_int("Supercell N₃ [2]: ", default=2)
                    freq_settings["scelphono"] = [n1, n2, n3]
                
                # DOS parameters
                print("\nPhonon DOS parameters:")
                max_freq = _nav_float("Maximum frequency for DOS (cm⁻¹) [2000]: ", default=2000)
                n_bins = _nav_int("Number of DOS bins [200]: ", default=200)
                projected = yes_no_prompt("Calculate atom-projected DOS?", "yes")
                
                freq_settings["pdos"] = {
                    "max_freq": max_freq,
                    "nbins": n_bins,
                    "projected": projected
                }
                
    else:
        # Custom settings
        print("\n=== CUSTOM FREQUENCY SETTINGS ===")
        
        # Mode selection
        print("\nFrequency calculation modes:")
        print("1: Gamma point only (default)")
        print("   - Molecular/cluster frequencies at q=0")
        print("   - Can calculate IR/Raman intensities")
        print("   - Time: ~1-3x optimization")
        print("2: Phonon dispersion")
        print("   - Full phonon band structure")
        print("   - Requires supercell calculation")
        print("   - Cannot calculate IR/Raman intensities")
        print("   - Time: ~4-20x optimization (supercell dependent)")
        
        mode_choice = _read_choice("Select mode (1-2) [1]: ", ("1", "2"), "1")
        
        if mode_choice == "1":
            freq_settings["mode"] = "GAMMA"
        else:
            freq_settings["mode"] = "DISPERSION"
            freq_settings["dispersion"] = True
            
            # Supercell settings
            print("\nSupercell for phonon calculation:")
            print("1: Automatic (2x2x2)")
            print("2: Custom expansion factors")
            print("3: Custom transformation matrix")
            supercell_choice = _read_choice("Select supercell method (1-3) [1]: ", ("1", "2", "3"), "1")
            
            if supercell_choice == "1":
                freq_settings["scelphono"] = [2, 2, 2]
            elif supercell_choice == "2":
                nx = _nav_int("Expansion in x [2]: ", default=2)
                ny = _nav_int("Expansion in y [2]: ", default=2)
                nz = _nav_int("Expansion in z [2]: ", default=2)
                freq_settings["scelphono"] = [nx, ny, nz]
            else:
                print("Enter 3x3 transformation matrix (9 integers):")
                matrix = []
                for i in range(3):
                    row = input(f"Row {i+1} (3 integers): ").split()
                    matrix.extend([int(x) for x in row])
                freq_settings["scelphono"] = matrix
            
            # Fourier interpolation
            use_interphess = yes_no_prompt("\nUse Fourier interpolation (INTERPHESS)?", "yes")
            if use_interphess:
                print("\nINTERPHESS settings:")
                l1 = _nav_int("L1 expansion factor [2]: ", default=2)
                l2 = _nav_int("L2 expansion factor [2]: ", default=2)
                l3 = _nav_int("L3 expansion factor [2]: ", default=2)
                print_level = _nav_int("Print level (0-2) [0]: ", default=0)
                freq_settings["interphess"] = {
                    "expand": [l1, l2, l3],
                    "print": print_level
                }
            
            # Wang correction for polar materials
            is_polar = yes_no_prompt("\nIs this a polar material (needs Wang correction)?", "no")
            if is_polar:
                print("\nWang correction requires high-frequency dielectric tensor.")
                print("Enter 9 tensor components (xx xy xz yx yy yz zx zy zz):")
                tensor_str = input("Tensor values: ").strip()
                if tensor_str:
                    tensor = [float(x) for x in tensor_str.split()]
                    if len(tensor) == 9:
                        freq_settings["wang"] = tensor
                    else:
                        print("Warning: Expected 9 values, Wang correction not applied.")
            
            # Ask for band structure calculation
            calc_bands = yes_no_prompt("\nCalculate phonon band structure?", "yes")
            if calc_bands:
                # Ask about calculation type
                print("\nPhonon band structure type:")
                print("1: Full band structure along paths")
                print("2: High-symmetry points only (quick check) - the Γ-point frequencies, 1×1×1 supercell")
                band_type = _nav_read("Select type (1-2) [1]: ", valid_set={"_choice_"}).strip() or "1"
                
                if band_type == "2":
                    # High-symmetry points only
                    freq_settings["high_symmetry_only"] = True
                    freq_settings["bands"] = {
                        "shrink": 1,
                        "npoints": 1,  # Only endpoints
                        "path": "AUTO"
                    }
                    print("\n✓ High-symmetry points mode selected")
                    # the supercell: auto (exact points), 1 1 1 (Γ only) or any (rounds 27, 28)
                    freq_settings["scelphono"] = ask_high_symmetry_supercell(freq_settings, parent)
                    print("  " + describe_supercell_choice(freq_settings["scelphono"]))
                else:
                    # Full band structure
                    freq_settings["bands"] = {
                        "shrink": _nav_int("Shrink factor for k-points [16]: ", default=16),
                        "npoints": _nav_int("Points per band segment [100]: ", default=100)
                    }
                    
                    # Band path
                    print("\nBand path definition:")
                    print("1: Automatic - Use standard path based on crystal symmetry")
                    print("2: Template selection - Choose from common band paths")
                    print("3: Custom labels - Specify path using labels (G, X, M, etc.)")
                    print("4: Fractional coordinates - Specify path using k-point vectors")
                    path_choice = _nav_read("Select path method (1-4) [1]: ", valid_set={"_choice_"}).strip() or "1"
                    
                    if path_choice == "1":
                        # Automatic path
                        freq_settings["bands"]["auto_path"] = True
                        
                        print("\nAutomatic path format:")
                        print("1: High-symmetry labels (CRYSTAL-compatible subset)")
                        print("2: K-point vectors (fractional coordinates)")
                        print("3: Literature path with vectors (comprehensive)")
                        print("4: SeeK-path full paths (extended Bravais lattice notation)")
                        format_choice = _nav_read("Select format (1-4) [1]: ", valid_set={"_choice_"}).strip() or "1"
                        
                        if format_choice == "1":
                            # Labels with CRYSTAL subset
                            freq_settings["bands"]["path_method"] = "labels"
                            freq_settings["bands"]["shrink"] = 0  # Use labels mode
                            freq_settings["bands"]["format"] = "labels"
                            print("\n✓ Will use automatic path with CRYSTAL-compatible labels")
                        elif format_choice == "2":
                            # K-point vectors
                            freq_settings["bands"]["path_method"] = "coordinates"
                            freq_settings["bands"]["path"] = "auto"
                            freq_settings["bands"]["format"] = "vectors"
                            print("\n✓ Will use automatic path with k-point vectors")
                        elif format_choice == "3":
                            # Literature path
                            freq_settings["bands"]["path_method"] = "coordinates"
                            freq_settings["bands"]["path"] = "auto"
                            freq_settings["bands"]["literature_path"] = True
                            freq_settings["bands"]["format"] = "literature"
                            print("\n✓ Will use comprehensive literature k-path")
                        else:
                            # SeeK-path full paths
                            freq_settings["bands"]["path_method"] = "coordinates"
                            freq_settings["bands"]["path"] = "auto"
                            freq_settings["bands"]["seekpath_full"] = True
                            freq_settings["bands"]["format"] = "seekpath"
                            print("\n✓ Will use SeeK-path full k-path with extended Bravais lattice notation")
                    
                    elif path_choice == "2":
                        # Template selection
                        print("\nSelect crystal system:")
                        print("1: Cubic")
                        print("2: Hexagonal")
                        print("3: Tetragonal")
                        print("4: Orthorhombic")
                        print("5: Monoclinic")
                        print("6: Triclinic")
                        
                        system_choice = _read_choice("Select system (1-6) [1]: ", ("1", "2", "3", "4", "5", "6"), "1")
                        
                        if system_choice == "1":
                            print("\nCubic templates:")
                            print("1: Simple cubic (sc)")
                            print("2: Face-centered cubic (fcc)")
                            print("3: Body-centered cubic (bcc)")
                            template_idx = _read_choice("Select template (1-3) [1]: ", ("1", "2", "3"), "1")
                            template_map = {"1": "cubic_simple", "2": "cubic_fc", "3": "cubic_bc"}
                            template_name = template_map.get(template_idx, "cubic_simple")
                        elif system_choice == "2":
                            template_name = "hexagonal"
                        elif system_choice == "3":
                            print("\nTetragonal templates:")
                            print("1: Simple tetragonal")
                            print("2: Body-centered tetragonal")
                            template_idx = _read_choice("Select template (1-2) [1]: ", ("1", "2"), "1")
                            template_map = {"1": "tetragonal_simple", "2": "tetragonal_bc"}
                            template_name = template_map.get(template_idx, "tetragonal_simple")
                        elif system_choice == "4":
                            print("\nOrthorhombic templates:")
                            print("1: Simple orthorhombic")
                            print("2: Base-centered orthorhombic (ab)")
                            print("3: Base-centered orthorhombic (bc)")
                            print("4: Face-centered orthorhombic")
                            template_idx = _read_choice("Select template (1-4) [1]: ", ("1", "2", "3", "4"), "1")
                            template_map = {"1": "orthorhombic_simple", "2": "orthorhombic_ab", 
                                          "3": "orthorhombic_bc", "4": "orthorhombic_fc"}
                            template_name = template_map.get(template_idx, "orthorhombic_simple")
                        elif system_choice == "5":
                            print("\nMonoclinic templates:")
                            print("1: Simple monoclinic")
                            print("2: Base-centered monoclinic")
                            template_idx = _read_choice("Select template (1-2) [1]: ", ("1", "2"), "1")
                            template_map = {"1": "monoclinic_simple", "2": "monoclinic_ac"}
                            template_name = template_map.get(template_idx, "monoclinic_simple")
                        else:
                            template_name = "triclinic"
                        
                        # Import BAND_PATHS from d3_kpoints
                        import sys
                        from pathlib import Path

                        try:
                            from mace.codes.crystal.d3.d3_kpoints import BAND_PATHS
                            if template_name in BAND_PATHS:
                                path_labels = BAND_PATHS[template_name]
                                # Convert to segment format
                                path = []
                                for i in range(len(path_labels) - 1):
                                    path.append(f"{path_labels[i]} {path_labels[i+1]}")
                                freq_settings["bands"]["path"] = path
                                freq_settings["bands"]["shrink"] = 0  # Labels mode
                                freq_settings["bands"]["template"] = template_name
                                print(f"\n✓ Using {template_name} template path")
                            else:
                                print(f"\nTemplate {template_name} not found, using default")
                                freq_settings["bands"]["path"] = ["G X", "X M", "M G"]
                                freq_settings["bands"]["shrink"] = 0
                        except ImportError:
                            print("\nCould not import templates, using default path")
                            freq_settings["bands"]["path"] = ["G X", "X M", "M G"]
                            freq_settings["bands"]["shrink"] = 0
                    
                    elif path_choice == "3":
                        # Custom labels
                        freq_settings["bands"]["shrink"] = 0  # Use labels mode
                        print("\nEnter band path as space-separated labels (e.g., G X M G):")
                        print("Note: Use G for Gamma point")
                        path_str = input("Path: ").strip()
                        labels = path_str.split() if path_str else ["G", "X", "M", "G"]
                        
                        # Convert to segments
                        path = []
                        for i in range(len(labels) - 1):
                            path.append(f"{labels[i]} {labels[i+1]}")
                        
                        freq_settings["bands"]["path"] = path
                        print(f"\n✓ Custom path set: {' → '.join(labels)}")
                    
                    else:
                        # Manual k-point entry with mixed mode option
                        use_mixed = yes_no_prompt("\nUse mixed label/coordinate segments?", "no")
                        
                        if use_mixed:
                            # Mixed path - each segment can be labels or coordinates
                            n_segments = _nav_int("Number of path segments: ")
                            path = []
                            freq_settings["bands"]["shrink"] = 16  # Default, will be adjusted
                            
                            for i in range(n_segments):
                                print(f"\nSegment {i+1}:")
                                print("1: Use high-symmetry labels (e.g., G X)")
                                print("2: Use fractional coordinates")
                                seg_type = _nav_read("Select type (1-2) [1]: ", valid_set={"_choice_"}).strip() or "1"
                                
                                if seg_type == "1":
                                    segment = input("Enter label pair (e.g., 'G X'): ").strip().upper()
                                    if len(segment.split()) == 2:
                                        path.append(segment)
                                        freq_settings["bands"]["shrink"] = 0  # Force labels mode
                                    else:
                                        _note_refused()      # kept as refused with no terminal: the run writes nothing
                                        print("Invalid format, using 'G X'")
                                        path.append("G X")
                                else:
                                    print("Enter fractional coordinates:")
                                    start_coords = [float(x) for x in input("Start point (3 values): ").split()]
                                    end_coords = [float(x) for x in input("End point (3 values): ").split()]
                                    path.append([start_coords, end_coords])
                            
                            freq_settings["bands"]["path"] = path
                            freq_settings["bands"]["mixed_path"] = True
                        else:
                            # All coordinates
                            n_segments = _nav_int("Number of path segments: ")
                            path = []
                            print("\nEnter fractional coordinates for each segment:")
                            for i in range(n_segments):
                                print(f"\nSegment {i+1}:")
                                start_coords = [float(x) for x in input("Start point (3 values): ").split()]
                                end_coords = [float(x) for x in input("End point (3 values): ").split()]
                                path.append([start_coords, end_coords])
                            freq_settings["bands"]["path"] = path
            
            # Ask for DOS calculation
            calc_dos = yes_no_prompt("\nCalculate phonon density of states?", "yes")
            if calc_dos:
                max_freq = _nav_float("Maximum frequency for DOS (cm⁻¹) [2000]: ", default=2000)
                n_bins = _nav_int("Number of DOS bins [200]: ", default=200)
                projected = yes_no_prompt("Calculate atom-projected DOS?", "yes")
                freq_settings["pdos"] = {
                    "max_freq": max_freq,
                    "nbins": n_bins,
                    "projected": projected
                }
            
            # Ask for INS calculation
            calc_ins = yes_no_prompt("\nCalculate INS (Inelastic Neutron Scattering) spectrum?", "no")
            if calc_ins:
                ins_max_freq = _nav_float("Maximum frequency for INS (cm⁻¹) [3000]: ", default=3000)
                ins_n_bins = _nav_int("Number of INS bins [300]: ", default=300)
                
                print("\nNeutron scattering type:")
                print("0: Coherent scattering only")
                print("1: Incoherent scattering only")
                print("2: Both coherent and incoherent")
                neutron_type = _nav_int("Select type (0-2) [2]: ", default=2)
                
                freq_settings["ins"] = {
                    "max_freq": ins_max_freq,
                    "nbins": ins_n_bins,
                    "neutron_type": neutron_type
                }
        
        # Numerical derivative method
        print("\nNumerical derivative method:")
        print("0: No NUMDERIV keyword (use CRYSTAL default)")
        print("   Uses CRYSTAL's default difference quotient formula")
        print("1: One displacement per atom (faster, less accurate)")
        print("   Uses forward difference: (g(x+t)-g(x))/t where t=0.001 Å")
        print("2: Two displacements per atom (default, recommended)")
        print("   Uses central difference: (g(x+t)-g(x-t))/2t where t=0.001 Å")
        print(NUMDERIV_ENTER)

        _ask_numderiv(freq_settings, parent_numderiv)
        
        # Skip IR/Raman section entirely for phonon dispersion calculations
        if freq_settings.get("mode") != "DISPERSION":
            # IR intensities (only ask if not already set by template)
            if "intensities" not in freq_settings:
                calc_ir = yes_no_prompt("\nCalculate IR intensities?", "no")
                if calc_ir:
                    freq_settings["intensities"] = True
            
            # Only ask about IR method if intensities are enabled and method not already set
            if freq_settings.get("intensities") and "ir_method" not in freq_settings:
                print("\nIR intensity calculation method:")
                print("1: Berry phase (INTPOL)")
                print("   - Best for: Periodic solids, semiconductors, insulators")
                print("   - Works well: Covalent materials, MOFs, zeolites, 2D materials")
                print("   - Limitations: Requires insulating state")
                print("   - Speed: Fast (+10-20% over base frequency)")
                print("   - Accuracy depends on k-point density")
                print("2: Wannier functions (INTLOC)")
                print("   - Best for: Molecular crystals, ionic solids")
                print("   - Works well: Systems with localized bonds/charges")
                print("   - Limitations: Requires insulating state, higher memory")
                print("   - Speed: Moderate (+20-30% over base frequency)")
                print("   - Can relocalize at each displaced geometry")
                print("3: CPHF/CPKS (INTCPHF - most accurate, default)")
                print("   - Best for: Any material (metals, semiconductors, insulators)")
                print("   - Works well: Small unit cells, high accuracy needed")
                print("   - Benefits: Analytical Born charges, enables Raman")
                print("   - Speed: Slowest (+50-100% over base frequency)")
                print("   - Memory: ~2x base requirement")
                
                print("\nNote: CPHF (3) is the default due to its broad applicability")
                print("      and highest accuracy for all material types")
                ir_method_choice = _read_choice("\nSelect method (1-3) [3]: ", ("1", "2", "3"), "3")
                ir_methods = {"1": "BERRY", "2": "WANNIER", "3": "CPHF"}
                freq_settings["ir_method"] = ir_methods[ir_method_choice]
                
                if freq_settings["ir_method"] == "WANNIER":
                    # Wannier function specific options
                    print("\nWannier function options:")
                    relocal = yes_no_prompt("Relocalize at each displaced geometry (RELOCAL)?", "no")
                    if relocal:
                        freq_settings["relocalize_wannier"] = True
                    
                elif freq_settings["ir_method"] == "CPHF":
                    # CPHF specific options
                    print("\nCPHF calculation options:")
                    try:
                        max_iter_input = _nav_read("Maximum CPHF iterations [30]: ", valid_set={"_choice_"}).strip()
                        max_iter = int(max_iter_input) if max_iter_input else 30
                    except ValueError:
                        _note_refused()      # kept as refused with no terminal: the run writes nothing
                        print("Invalid input, using default value of 30")
                        max_iter = 30
                    freq_settings["cphf_max_iter"] = max_iter
                    
                    try:
                        tol_input = _nav_read("CPHF convergence tolerance (10^-x) [6]: ", valid_set={"_choice_"}).strip()
                        tol = float(tol_input) if tol_input else 6
                    except ValueError:
                        _note_refused()      # kept as refused with no terminal: the run writes nothing
                        print("Invalid input, using default value of 6")
                        tol = 6
                    freq_settings["cphf_tolerance"] = tol
            
            # IR intensities asked for (Raman sets "intensities" too: INTRAMAN needs INTENS)
            ir_chosen = bool(freq_settings.get("intensities"))

            # Skip Raman prompt if already configured by template
            if "raman" not in freq_settings:
                # Raman intensities (requires CPHF)
                calc_raman = yes_no_prompt("\nCalculate Raman intensities? (requires CPHF)", "no")
                if calc_raman:
                    freq_settings["raman"] = True
                    freq_settings["intensities"] = True  # IR is required for Raman
                    freq_settings["ir_method"] = "CPHF"  # Force CPHF for Raman
                    
                    # Set CPHF parameters if not already set
                    if "cphf_max_iter" not in freq_settings:
                        freq_settings["cphf_max_iter"] = 30
                    if "cphf_tolerance" not in freq_settings:
                        freq_settings["cphf_tolerance"] = 6
            
            
            # Spectral generation
            if freq_settings.get("intensities") or freq_settings.get("raman"):
                print("\n=== SPECTRAL GENERATION OPTIONS ===")
                
                # Check if user wants minimal calculations
                if ir_chosen:
                    print("\nIR spectrum plot generation:")
                    print("  Note: IR intensities are ALWAYS calculated when IR is selected")
                    print("  You're choosing whether to also generate a spectrum plot")
                    print("\n  Options:")
                    print("  - Minimal (no plot): Only intensities in .out file")
                    print("  - Full (with plot): Intensities + broadened spectrum (IRSPEC)")
                    print("\n  Computational cost:")
                    print("  - Spectrum generation adds <1% to total calculation time")
                    print("  - Can be generated later from .out file if needed")
                    generate_ir_plot = yes_no_prompt("Generate IR spectrum plot?", "yes")
                    if generate_ir_plot:
                        freq_settings["irspec"] = True
                    else:
                        freq_settings["minimal_ir"] = True
                        freq_settings["irspec"] = False
                
                if freq_settings.get("raman"):
                    print("\nRaman spectrum plot generation:")
                    print("  Note: Raman activities are ALWAYS calculated when Raman is selected")
                    print("  You're choosing whether to also generate a spectrum plot")
                    print("\n  Options:")
                    print("  - Minimal (no plot): Only activities in .out file")
                    print("  - Full (with plot): Activities + broadened spectrum (RAMSPEC)")
                    print("\n  Computational cost:")
                    print("  - Spectrum generation adds <1% to total calculation time")
                    print("  - Can be generated later from .out file if needed")
                    generate_raman_plot = yes_no_prompt("Generate Raman spectrum plot?", "yes")
                    if generate_raman_plot:
                        freq_settings["ramspec"] = True
                    else:
                        freq_settings["minimal_raman"] = True
                        freq_settings["ramspec"] = False
                
                # A spectrum asked for: its IRSPEC/RAMSPEC settings (manual sec. 8.6-8.7).
                # An answer at CRYSTAL's own default writes no keyword.
                if freq_settings.get("irspec") or freq_settings.get("ramspec"):
                    print("\nSpectrum plotting settings (Enter keeps CRYSTAL's defaults):")
                    print("  Default range: 0 to the highest mode + 400 cm⁻¹ (IR), 0 to 1.3 x the highest mode (Raman)")
                    custom_range = yes_no_prompt("Customize spectral range?", "no")
                    if custom_range:
                        min_freq = _nav_float("Minimum frequency (cm⁻¹) [0]: ", default=0)
                        max_freq = _nav_float("Maximum frequency (cm⁻¹) [4000]: ", default=4000)
                        freq_settings["spec_range"] = [min_freq, max_freq]

                    # LENSTEP: the spacing of the spectrum's points
                    step = _nav_float("Spectrum step size (cm⁻¹) [1]: ", default=1)
                    if step != 1:
                        freq_settings["spec_step"] = step

                    # Line shape: IRSPEC GAUSS (the raw absorbance spectrum), RAMSPEC VOIGT 0
                    print("\nLine broadening type:")
                    print("1: Lorentzian (default)")
                    print("2: Gaussian (IR: absorbance spectrum only)")
                    broadening = _read_choice("Select broadening (1-2) [1]: ", ("1", "2"), "1")
                    gaussian = broadening == "2"
                    if gaussian:
                        if freq_settings.get("irspec"):
                            freq_settings["spec_gaussian"] = True
                        if freq_settings.get("ramspec"):
                            freq_settings["raman_voigt"] = 0.0

                    # DAMPFAC: the peak width (the FWHM of the Raman peaks)
                    if gaussian:
                        width = _nav_float("Gaussian FWHM (cm⁻¹) [8]: ", default=8)
                    else:
                        width = _nav_float("Lorentzian FWHM (cm⁻¹) [8]: ", default=8)
                    if width != 8:
                        freq_settings["spec_dampfac"] = width

                # RAMANEXP: the experimental temperature and laser in the Raman intensities
                if freq_settings.get("ramspec"):
                    use_ramanexp = yes_no_prompt("\nUse RAMANEXP for experimental conditions?", "no")
                    if use_ramanexp:
                        print("\nRAMANEXP takes into account experimental conditions")
                        print("(temperature, incoming laser) in the calculation of Raman intensities")
                        print("Common laser wavelengths (nm): 488, 514.5, 532, 633, 785, 1064")
                        ramanexp_temp = _nav_float("Temperature (K) [298.15]: ", default=298.15)
                        ramanexp_laser = _nav_float("Laser wavelength (nm) [532]: ", default=532)
                        freq_settings["ramanexp"] = [ramanexp_temp, ramanexp_laser]
        
        # Thermodynamic properties
        if freq_settings.get("mode") == "GAMMA":
            calc_thermo = yes_no_prompt("\nCalculate thermodynamic properties?", "no")
            if calc_thermo:
                freq_settings["thermo"] = True
                print("\nThermodynamic calculation settings:")
                n_temps = _nav_int("Number of temperature points [20]: ", default=20)
                t_min = _nav_float("Minimum temperature (K) [0]: ", default=0)
                t_max = _nav_float("Maximum temperature (K) [400]: ", default=400)
                freq_settings["temprange"] = (n_temps, t_min, t_max)
        
        # Atomic projection
        print("\n=== VIBRATIONAL ANALYSIS OPTIONS ===")
        atom_proj = yes_no_prompt("Calculate atom-projected vibrational modes?", "yes")
        if atom_proj:
            freq_settings["atom_proj"] = True
        
        # Zero-point energy
        if freq_settings.get("mode") == "GAMMA":
            calc_zpe = yes_no_prompt("Calculate zero-point energy?", "yes")
            if calc_zpe:
                freq_settings["calc_zpe"] = True
        
        # Mode tracking
        if freq_settings.get("mode") == "GAMMA":
            track_modes = yes_no_prompt("Enable mode tracking (useful for optimization)?", "no")
            if track_modes:
                freq_settings["mode_tracking"] = True
        
        # Restart options
        print("\n=== RESTART AND PARALLELIZATION ===")
        ask_restart = yes_no_prompt("Configure restart capability?", "no")
        if ask_restart:
            freq_settings["restart"] = True
            checkpoint_interval = _nav_int("Checkpoint interval (calculations) [10]: ", default=10)
            freq_settings["checkpoint_interval"] = checkpoint_interval
        
        # Parallelization
        parallel_disp = yes_no_prompt("Enable parallel displacement calculations?", "yes")
        if parallel_disp:
            freq_settings["parallel_disp"] = True
    
    # Ask if user wants to configure advanced settings
    configure_advanced = yes_no_prompt("\nConfigure advanced frequency settings?", "no")
    
    if configure_advanced:
        # Special features for specific systems
        print("\n=== SPECIAL FEATURES ===")
        
        # Eckart conditions: CRYSTAL's default (FREQCALC "ECKART ... [default]", manual p. 215); No
        # writes NOECKART ("Eckart conditions not imposed to the Hessian", p. 217). A parent's
        # NOECKART is the default, as the follow-up rule asks.
        apply_eckart = yes_no_prompt("Apply Eckart conditions (remove rot/trans)?",
                                     "no" if (parent_freq or {}).get("eckart") is False else "yes")
        freq_settings["eckart"] = apply_eckart
        
        # Anharmonic corrections
        if freq_settings.get("mode") == "GAMMA" and not freq_settings.get("anharm"):
            calc_anharm = yes_no_prompt("Calculate anharmonic corrections?", "no")
            if calc_anharm:
                print("\nAnharmonic correction methods:")
                print("1: ANHARM - X-H stretching modes only")
                print("2: ANHAPES - Selected modes with PES scan")
                print("3: VSCF - Vibrational SCF (all modes)")
                print("4: VCI - Vibrational CI (most accurate)")
                
                anharm_choice = _nav_read("Select method (1-4): ", valid_set={"_choice_"}).strip()
                
                if anharm_choice == "1":
                    freq_settings["anharm"] = True
                    # ANHARM specific settings handled elsewhere
                elif anharm_choice == "2":
                    freq_settings["anhapes"] = True
                    n_modes = _nav_int("Number of modes to scan [3]: ", default=3)
                    freq_settings["anhapes_modes"] = []
                    for i in range(n_modes):
                        mode = _nav_int(f"Mode number {i+1}: ")
                        freq_settings["anhapes_modes"].append(mode)
                elif anharm_choice == "3":
                    freq_settings["vscf"] = True
                    print("\nVSCF settings:")
                    vscf_level = _nav_int("VSCF level (1-4) [2]: ", default=2)
                    freq_settings["vscf_level"] = vscf_level
                elif anharm_choice == "4":
                    freq_settings["vci"] = True
                    print("\nVCI settings:")
                    vci_level = _nav_int("VCI level (1-4) [2]: ", default=2)
                    freq_settings["vci_level"] = vci_level
                    max_quanta = _nav_int("Maximum quanta sum [4]: ", default=4)
                    freq_settings["vci_max_quanta"] = max_quanta
        
        # Print level
        print("\n=== OUTPUT CONTROL ===")
        print("Print level for frequency calculation:")
        print("0: Minimal output")
        print("1: Standard output (default)")
        print("2: Detailed output")
        print("3: Debug output")
        print_level = _nav_int("Select print level (0-3) [1]: ", default=1)
        freq_settings["print_level"] = print_level
        
        # Mode following for difficult cases
        if freq_settings.get("mode") == "GAMMA":
            mode_follow = yes_no_prompt("\nEnable mode following (for nearly degenerate modes)?", "no")
            if mode_follow:
                freq_settings["mode_following"] = True
        
        # Symmetry handling
        print("\nSymmetry handling:")
        print("1: Use full symmetry (default)")
        print("2: Reduce symmetry for mode analysis")
        print("3: No symmetry")
        sym_choice = _nav_read("Select symmetry option (1-3) [1]: ", valid_set={"_choice_"}).strip() or "1"
        
        if sym_choice == "2":
            freq_settings["reduce_symmetry"] = True
        elif sym_choice == "3":
            freq_settings["no_symmetry"] = True
    
    return freq_settings


def get_frequency_configuration(*args, **kwargs):
    """Frequency configuration with 'press b to go back' navigation (opt-in).

    Thin wrapper over _get_frequency_configuration_impl run through the back controller.
    The questionnaire is pure (the only write, f.write("END"), happens later at
    write-time), so replay on a back request is side-effect free.
    """
    return _run_with_back(lambda: _get_frequency_configuration_impl(*args, **kwargs))


def _get_frequency_configuration_impl(current_settings: Optional[Dict[str, Any]] = None,
                              shared_mode: bool = False) -> Dict[str, Any]:
    """
    Get frequency calculation configuration from user.
    
    This function handles all frequency calculation types:
    - FREQCALC (harmonic)
    - ANHARM (anharmonic X-H)
    - ANHAPES (anharmonic PES)
    - VSCF/VCI (anharmonic vibrational methods)
    
    Args:
        current_settings: Current settings (for CRYSTALOptToD12.py compatibility)
        shared_mode: If True, configuration will be used for multiple files
        
    Returns:
        Dict containing frequency calculation settings
    """
    from .d12_constants import yes_no_prompt, get_user_input
    
    freq_config = {}
    
    # First determine the frequency calculation type
    print("\nFrequency calculation type:")
    print("1: FREQCALC - Harmonic frequencies (standard)")
    print("   - Calculates all normal modes")
    print("   - Can include IR/Raman intensities")
    print("   - Phonon dispersion for solids")
    print("2: ANHARM - Anharmonic X-H stretching")
    print("   - For X-H or X-D bonds only")
    print("   - More accurate frequencies for hydrogen stretching")
    print("   - Calculates anharmonic corrections")
    
    freq_type_choice = _read_choice("Select type (1-2) [1]: ", ("1", "2"), "1")
    
    if freq_type_choice == "2":
        # ANHARM calculation
        freq_config["freq_mode"] = "ANHARM"
        freq_config.update(_get_anharm_configuration())
    else:
        # FREQCALC calculation (default)
        freq_config["freq_mode"] = "FREQCALC"
        parent_freq = (current_settings or {}).get("freq_settings") or {}
        freq_config.update(_get_freqcalc_configuration(parent_freq.get("numderiv"), parent_freq,
                                                       None if shared_mode else current_settings))
    
    return freq_config


def _get_freqcalc_configuration(parent_numderiv=None, parent_freq=None, parent=None) -> Dict[str, Any]:
    """Get FREQCALC (harmonic frequency) configuration"""
    from .d12_constants import yes_no_prompt
    
    # Get the advanced frequency settings directly
    freq_settings = get_advanced_frequency_settings(parent_numderiv, parent_freq, parent)
    
    # Build the configuration with settings at the top level
    freq_config = {
        **freq_settings,  # Unpack all frequency settings at top level
        "tolerances": {
            "TOLINTEG": DEFAULT_FREQ_SETTINGS["TOLINTEG"],
            "TOLDEE": DEFAULT_FREQ_SETTINGS["TOLDEE"],
        }
    }
    
    return freq_config


def _get_anharm_configuration() -> Dict[str, Any]:
    """Get ANHARM configuration for anharmonic X-H stretching"""
    from .d12_constants import yes_no_prompt
    
    anharm_config = {"anharm_settings": {}}
    settings = anharm_config["anharm_settings"]
    
    print("\nAnharmonic X-H stretching calculation settings:")
    print("This calculates anharmonic frequencies for X-H or X-D bonds")
    print("The hydrogen atom is displaced along the X-H direction")
    
    # Get H atom label
    h_atom = input("\nEnter label (atom number) of H/D atom to displace: ").strip()
    try:
        settings["h_atom"] = int(h_atom)
    except ValueError:
        _note_refused()      # kept as refused with no terminal: the run writes nothing
        print("Invalid atom label, using atom 1")
        settings["h_atom"] = 1
    
    # Ask about symmetry
    keep_sym = yes_no_prompt(
        "\nMaintain symmetry (move all equivalent H atoms)?",
        "no"
    )
    if keep_sym:
        settings["keep_symmetry"] = True
    
    # Ask about points
    use_26 = yes_no_prompt(
        "\nUse extended 26-point grid (more accurate but slower)?",
        "no"
    )
    if use_26:
        settings["points26"] = True
    
    # Ask about isotopes
    calc_isotopes = yes_no_prompt(
        "\nCalculate isotope effects (H→D substitution)?",
        "no"
    )
    if calc_isotopes:
        n_isotopes = _nav_int("Number of isotopic substitutions: ", default=1)
        settings["isotopes"] = []
        for i in range(n_isotopes):
            label = _nav_int(f"  Atom label for substitution {i+1}: ")
            mass = _nav_float(f"  New mass (amu) [2.014 for D]: ", default=2.014)
            settings["isotopes"].append((label, mass))
    
    # ANHARM uses tight tolerances
    anharm_config["tolerances"] = {
        "TOLINTEG": "10 10 10 11 40",
        "TOLDEE": 12
    }
    
    return anharm_config




def write_frequency_calculation(f, calc_settings: Dict[str, Any], geometry_ended: bool = False):
    """
    Write frequency calculation section to D12 file.
    
    Args:
        f: File handle
        calc_settings: Dictionary containing all calculation settings
        geometry_ended: Whether the geometry section has been closed with END
    """
    freq_mode = calc_settings.get("freq_mode", "FREQCALC")
    
    if freq_mode == "ANHARM":
        # ANHARM goes outside geometry block
        if not geometry_ended:
            f.write("END\n")
        
        # Convert format from UI to d12creation
        anharm_settings = calc_settings.get("anharm_settings", {})
        converted_anharm = {
            "atom_label": anharm_settings.get("h_atom", 1),
            "keepsymm": anharm_settings.get("keep_symmetry", False),
            "points": 26 if anharm_settings.get("points26", False) else 7
        }
        
        # Handle isotopes format conversion
        if "isotopes" in anharm_settings:
            isotope_dict = {}
            for atom_label, mass in anharm_settings["isotopes"]:
                isotope_dict[atom_label] = mass
            converted_anharm["isotopes"] = isotope_dict
        
        write_anharm_section(f, converted_anharm)
        
    else:  # freq_mode == "FREQCALC" (default)
        # FREQCALC goes inside geometry block
        # Extract crystal system and space group if available
        crystal_system = calc_settings.get("crystal_system", None)
        space_group = calc_settings.get("space_group", None)
        optimization_section = calc_settings.get("optimization_section", None)
        write_frequency_section(f, calc_settings.get("freq_settings", {}), 
                              crystal_system, space_group, optimization_section)


def write_minimal_raman_section(f):
    """
    Write a minimal Raman calculation section with CPHF
    This produces exactly:
    FREQCALC
    INTENS
    INTRAMAN
    INTCPHF
    ENDCPHF
    ENDFREQ
    """
    print("FREQCALC", file=f)
    print("INTENS", file=f)
    print("INTRAMAN", file=f)
    print("INTCPHF", file=f)
    print("ENDCPHF", file=f)
    print("ENDFREQ", file=f)


def get_auto_phonon_path(crystal_system: str = None, space_group: int = None, 
                        shrink: int = 16, format_type: str = "labels",
                        lattice_type: str = "P", band_settings: Dict[str, Any] = None,
                        optimization_section: str = None) -> List:
    """
    Generate automatic phonon band path based on crystal system and space group.
    
    Args:
        crystal_system: Crystal system (cubic, hexagonal, tetragonal, etc.)
        space_group: Space group number (1-230)
        shrink: Shrink factor for k-points (0 for labels, >0 for coordinates)
        format_type: "labels", "vectors", "literature", or "seekpath"
        lattice_type: Lattice centering type (P, F, I, C, etc.)
        band_settings: Band configuration settings dict
        optimization_section: Optimization output text for structure extraction
        
    Returns:
        List of path segments
    """
    # Import the d3_config functions for consistency
    if get_band_path_from_symmetry is None:
        # Fallback if imports at module level failed
        return ["G X", "X M", "M G"]
    
    # For format_type == "seekpath", get SeeK-path full path
    if format_type == "seekpath" and get_seekpath_full_kpath:
        with _output_as_file(optimization_section) as out_file:
            result = get_seekpath_full_kpath(space_group, lattice_type, out_file, cell="primitive")
        if result:
            coord_segments, kpath_info = result
            # Store k-path source info if band_settings provided
            if band_settings:
                if kpath_info.get("source") == "literature":
                    band_settings["kpath_source"] = "literature"
                elif kpath_info.get("source") == "default":
                    band_settings["kpath_source"] = "default"
                elif kpath_info.get("has_inversion"):
                    band_settings["kpath_source"] = "seekpath_inv"
                else:
                    band_settings["kpath_source"] = "seekpath_noinv"
            # Convert to shrink-scaled integer coordinates for DISPERSION
            int_segments = []
            for seg in coord_segments:
                int_seg = [
                    int(round(seg[0] * shrink)), int(round(seg[1] * shrink)), int(round(seg[2] * shrink)),
                    int(round(seg[3] * shrink)), int(round(seg[4] * shrink)), int(round(seg[5] * shrink))
                ]
                int_segments.append(int_seg)
            return int_segments
    
    # For format_type == "literature", get comprehensive path
    if format_type == "literature" and get_literature_kpath_vectors:
        coord_segments = get_literature_kpath_vectors(space_group, lattice_type)
        if coord_segments:
            # Store k-path source info if band_settings provided
            if band_settings:
                band_settings["kpath_source"] = "literature"
            # Convert to shrink-scaled integer coordinates for DISPERSION
            int_segments = []
            for seg in coord_segments:
                int_seg = [
                    int(round(seg[0] * shrink)), int(round(seg[1] * shrink)), int(round(seg[2] * shrink)),
                    int(round(seg[3] * shrink)), int(round(seg[4] * shrink)), int(round(seg[5] * shrink))
                ]
                int_segments.append(int_seg)
            return int_segments
    
    # Get appropriate band path based on symmetry
    if get_band_path_from_symmetry and get_crystal_system_from_space_group:
        # Use d3_config functions for consistency
        path_labels = get_band_path_from_symmetry(space_group, lattice_type)
        crystal_sys = get_crystal_system_from_space_group(space_group, lattice_type)
        
        if format_type == "labels" or shrink == 0:
            # Return label-based path
            if band_settings:
                band_settings["kpath_source"] = "default"
            segments = []
            for i in range(len(path_labels) - 1):
                segments.append(f"{path_labels[i]} {path_labels[i+1]}")
            return segments
        
        elif get_kpoint_coordinates_from_labels:
            # Return coordinate-based path ("vectors", and any other coordinate format)
            if band_settings:
                band_settings["kpath_source"] = "default"
            coord_segments = get_kpoint_coordinates_from_labels(path_labels, space_group, lattice_type)
            if coord_segments:
                # Convert to shrink-scaled integer coordinates
                int_segments = []
                for seg in coord_segments:
                    int_seg = [
                        int(round(seg[0] * shrink)), int(round(seg[1] * shrink)), int(round(seg[2] * shrink)),
                        int(round(seg[3] * shrink)), int(round(seg[4] * shrink)), int(round(seg[5] * shrink))
                    ]
                    int_segments.append(int_seg)
                return int_segments
    
    # Fallback to simple cubic path if no specific path found
    if shrink == 0:
        return ["G X", "X M", "M G", "G R"]
    else:
        # Simple cubic path in fractional coordinates scaled by shrink
        return [
            [0, 0, 0, shrink//2, 0, 0],      # G to X
            [shrink//2, 0, 0, shrink//2, shrink//2, 0],  # X to M
            [shrink//2, shrink//2, 0, 0, 0, 0],          # M to G
            [0, 0, 0, shrink//2, shrink//2, shrink//2]   # G to R
        ]


class PhononDispersionRefused(ValueError):
    """A phonon dispersion was asked of a system MACE does not write it for."""


# The "High-symmetry points only" deck's supercell (rounds 27 and 28): "auto" is the smallest
# supercell that makes the points of the deck's own BANDS path exact; 1 1 1 (Gamma only) or any
# supercell stays a choice on every surface. CRYSTAL23 manual sec. 8.8, eq. 8.24 (p. 233): W_k sums
# M^-1/2 H_g M^-1/2 exp(ik.g) over the cells g of the SCELPHONO supercell, so k is exact only when
# k.T is an integer for every supercell translation T. SCELPHONO's matrix is in the primitive cell's
# vectors (p. 73) and a BANDS record is k = record / ISS in the same basis (p. 234), so a diagonal
# supercell needs, per periodic axis, the lcm of the reduced denominators of the points' coordinate.
# A smaller non-diagonal supercell is not looked for.
PHONON_SUPERCELL_AUTO = "auto"
# The answer Enter gives. 1 1 1 until the diamond test run (P6-HPCC) has passed; then "auto".
HIGH_SYMMETRY_SUPERCELL_DEFAULT = "1 1 1"
HIGH_SYMMETRY_SUPERCELL_PROMPT = ("Supercell [auto: the smallest that makes the path's points exact; "
                                  "1 1 1: Γ only; or n1 n2 n3]")
HIGH_SYMMETRY_GAMMA_TEXT = ("A 1×1×1 supercell: the Γ-point frequencies, plotted along the path's "
                            "high-symmetry points (the same at every point; use a larger supercell for "
                            "a real dispersion)")
_PERIODIC_AXES = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}


def is_auto_supercell(value) -> bool:
    return isinstance(value, str) and value.strip().lower() == PHONON_SUPERCELL_AUTO


def parse_phonon_supercell(value):
    """A supercell answer as the settings store it: "auto", [n1, n2, n3] or a 3x3 matrix by rows
    (9 integers). Raises ValueError with the reason for anything else."""
    if is_auto_supercell(value):
        return PHONON_SUPERCELL_AUTO
    if isinstance(value, (list, tuple)):
        parts = [str(v) for v in value]
    else:
        parts = str(value or "").replace("×", " ").replace("x", " ").replace("X", " ").replace(",", " ").split()
    try:
        numbers = [int(p) for p in parts]
    except ValueError:
        numbers = None
    if numbers is None or len(numbers) not in (3, 9):
        raise ValueError(f"'{value}' is not a supercell: answer auto, 1 1 1 (Γ only), n1 n2 n3 "
                         f"or a 3x3 matrix by rows (9 integers)")
    if len(numbers) == 3 and min(numbers) < 1:
        raise ValueError(f"'{value}': each expansion factor is a whole number of 1 or more")
    if len(numbers) == 9:
        m = numbers
        det = (m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
               + m[2] * (m[3] * m[7] - m[4] * m[6]))
        if det == 0:
            raise ValueError(f"'{value}': the matrix is singular (determinant 0)")
    return numbers


def supercell_answer_text(value) -> str:
    """The answer that gives ``value`` back: "auto", "n1 n2 n3" or the 9 integers."""
    if is_auto_supercell(value):
        return PHONON_SUPERCELL_AUTO
    return " ".join(str(v) for v in value)


def bands_path_points(deck_lines, dimensionality="CRYSTAL"):
    """The k points of a FREQCALC BANDS block (the integer records after ``BANDS`` / ``ISS NSUB`` /
    ``NLINE``, manual p. 234) as Fractions of the primitive reciprocal vectors, one tuple per point:
    3 coordinates for a crystal, 2 for a slab, 1 for a polymer."""
    from fractions import Fraction
    lines = [str(l).strip() for l in deck_lines]
    i = lines.index("BANDS")
    iss = int(lines[i + 1].split()[0])
    if iss <= 0:
        raise ValueError("the BANDS path is given by labels (ISS 0), not integer records")
    p = _PERIODIC_AXES.get(str(dimensionality or "CRYSTAL").upper(), 3)
    points = []
    for k in range(int(lines[i + 2].split()[0])):
        rec = [int(t) for t in lines[i + 3 + k].split()]
        if p == 0 or len(rec) != 2 * p:
            raise ValueError(f"BANDS record '{lines[i + 3 + k]}' has not 2 x {p} integers")
        points += [tuple(Fraction(c, iss) for c in rec[:p]), tuple(Fraction(c, iss) for c in rec[p:])]
    return points


def exact_path_supercell(path_points, dimensionality="CRYSTAL"):
    """The smallest diagonal SCELPHONO supercell (a 3x3 matrix by rows) whose translations make every
    point of ``path_points`` (bands_path_points) exact: per periodic axis, the lcm of the reduced
    denominators of that coordinate; a slab's third and a polymer's other factors are 1."""
    import math
    from fractions import Fraction
    dim = str(dimensionality or "CRYSTAL").upper()
    if dim == "MOLECULE":
        raise PhononDispersionRefused("a MOLECULE has no phonon supercell")
    factors = [1, 1, 1]
    for axis in range(_PERIODIC_AXES.get(dim, 3)):
        for point in path_points:
            factors[axis] = math.lcm(factors[axis], Fraction(point[axis]).denominator)
    return [factors[0], 0, 0, 0, factors[1], 0, 0, 0, factors[2]]


def primitive_atom_count(output_text) -> Optional[int]:
    """The atoms of the cell CRYSTAL computes (its last "ATOMS IN THE UNIT CELL:"), or None."""
    import re
    found = re.findall(r"ATOMS IN THE UNIT CELL:\s*(\d+)", output_text or "")
    return int(found[-1]) if found else None


def describe_supercell(matrix, dimensionality="CRYSTAL", atoms=None) -> str:
    """'2 4 4 (64 atoms)': a diagonal matrix's periodic factors (else its 9 integers) and the
    supercell's atom count when the cell's is known."""
    import math
    p = max(1, _PERIODIC_AXES.get(str(dimensionality or "CRYSTAL").upper(), 3))
    diagonal = all(matrix[i] == 0 for i in (1, 2, 3, 5, 6, 7))
    text = " ".join(str(matrix[i]) for i in (0, 4, 8)[:p]) if diagonal else " ".join(str(v) for v in matrix)
    if atoms:
        m = matrix
        cells = abs(m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
                    + m[2] * (m[3] * m[7] - m[4] * m[6]))
        text += f" ({cells * atoms} atoms)"
    return text


def resolve_auto_supercell(freq_settings, crystal_system=None, space_group=None, optimization_section=None,
                           dimensionality="CRYSTAL"):
    """("auto"'s matrix, the FREQCALC block written after SCELPHONO): the block is written once,
    with the deck's own BANDS path, and the matrix is the rule's for that path."""
    import io
    body = io.StringIO()
    rest = {k: v for k, v in freq_settings.items() if k != "scelphono"}
    write_frequency_section(body, rest, crystal_system, space_group, optimization_section,
                            dimensionality=dimensionality)
    lines = body.getvalue().splitlines()
    if "BANDS" not in lines:
        raise PhononDispersionRefused("SCELPHONO auto computes the supercell from the phonon band path, "
                                      "and this deck has no BANDS path; give n1 n2 n3")
    matrix = exact_path_supercell(bands_path_points(lines, dimensionality), dimensionality)
    return matrix, body.getvalue()


def auto_supercell_preview(freq_settings, parent) -> Optional[str]:
    """What "auto" gives for this parent ('2 4 4 (64 atoms)'), or None when the parent is not known
    yet (a plan, a batch's shared settings) or its path cannot be worked out here."""
    if not isinstance(parent, dict) or not parent.get("optimization_content"):
        return None
    dim = parent.get("dimensionality") or "CRYSTAL"
    if str(dim).upper() == "MOLECULE":
        return None
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            matrix, _ = resolve_auto_supercell(copy.deepcopy(freq_settings), None, parent.get("spacegroup"),
                                               parent["optimization_content"], dim)
    except Exception:  # boundary: a preview only; the deck writer reports any real problem
        return None
    return describe_supercell(matrix, dim, primitive_atom_count(parent["optimization_content"]))


def ask_high_symmetry_supercell(freq_settings, parent=None, read=None, say=print):
    """The "High-symmetry points only" supercell question (opt2d12 and the planner ask the same):
    returns the answer as stored ("auto", [n1, n2, n3] or 9 integers)."""
    preview = auto_supercell_preview(dict(freq_settings, scelphono=PHONON_SUPERCELL_AUTO), parent)
    say("\nPhonon supercell (SCELPHONO) for the high-symmetry points:")
    say("  auto: the smallest supercell that makes the path's points exact (their real frequencies; "
        + (f"here auto → {preview})" if preview else "worked out when the deck is written)"))
    say("  1 1 1: the Γ-point frequencies at every point of the path (the 1×1×1 cell)")
    say("  n1 n2 n3: that supercell (or a 3x3 matrix by rows, 9 integers)")
    for _ in range(10):
        if read is None:
            # HIGH_SYMMETRY_SUPERCELL_PROMPT, written out: Setup's prompt scan reads the literal
            answer = _nav_read("Supercell [auto: the smallest that makes the path's points exact; 1 1 1: Γ only; "
                               f"or n1 n2 n3] [{HIGH_SYMMETRY_SUPERCELL_DEFAULT}]: ").strip()
        else:
            answer = read(f"{HIGH_SYMMETRY_SUPERCELL_PROMPT} [{HIGH_SYMMETRY_SUPERCELL_DEFAULT}]: ").strip()
        try:
            return parse_phonon_supercell(answer or HIGH_SYMMETRY_SUPERCELL_DEFAULT)
        except ValueError as e:
            say(f"  {e}")
    raise ValueError("no supercell answer was given")


def describe_supercell_choice(value) -> str:
    """What the chosen high-symmetry supercell computes, said after the answer."""
    if is_auto_supercell(value):
        return ("auto: the smallest supercell that makes the path's points exact, worked out from "
                "the path when the deck is written")
    if list(value) in ([1, 1, 1], [1, 0, 0, 0, 1, 0, 0, 0, 1]):
        return HIGH_SYMMETRY_GAMMA_TEXT
    return (f"A {'×'.join(str(v) for v in value) if len(value) == 3 else ' '.join(str(v) for v in value)} "
            f"supercell: the frequencies at the path's points it makes exact")


# FREQCALC DISPERSION options not written for a slab: WANG is for 3D systems
# only (manual p.234); the others take dimension-dependent input and were not
# run on CRYSTAL23 for a slab (the measured slab decks are SCELPHONO 2x2 +
# DISPERSION + BANDS, and SCELPHONO 2x2 + DISPERSION + PDOS: h-BN, HSEsol-3c,
# for the 1.1.6 example suite, "INTEGRAL OF THE TOTAL PDOS: 6.00000").
_SLAB_DISPERSION_UNSUPPORTED = {
    "wang": "WANG is for 3D systems only (manual p.234)",
    "interphess": "INTERPHESS has not been run on CRYSTAL23 for a slab",
    "ins": "INS has not been run on CRYSTAL23 for a slab",
}
# The same for a polymer. Measured on CRYSTAL23 (trans-polyacetylene, rod group
# 1, HSEsol-3c): SCELPHONO "2" (1 real, manual p.73) + DISPERSION + BANDS +
# PDOS ran; BANDS reads I1 J1 from each record ("2 100 / 1 / 0 1" went from
# Gamma to (1,0,0)/2), and a 6-integer 3D record "0 0 0 1 0 0" stayed at Gamma.
_POLYMER_DISPERSION_UNSUPPORTED = {
    "wang": "WANG is for 3D systems only (manual p.234)",
    "interphess": "INTERPHESS has not been run on CRYSTAL23 for a polymer",
    "ins": "INS has not been run on CRYSTAL23 for a polymer",
}


def slab_corresponding_group(output_text) -> Optional[Tuple[int, str]]:
    """(corresponding space group, lattice letter) a slab's output prints.

    A slab names its layer group and its corresponding space group
    ("TWO-SIDED PLANE GROUP N. 78 : P -6 M 2", "CORRESPONDING SPACE GROUP N.
    187"); the k path is that space group's, as opt2d3 takes it.
    """
    import re
    m = re.search(r'CORRESPONDING SPACE GROUP N\.\s*(\d+)', output_text or "")
    if not m:
        return None
    lat = re.search(r'PLANE GROUP N\.\s*\d+\s*:\s*([A-Z])', output_text)
    return int(m.group(1)), (lat.group(1) if lat else "P")


def _seekpath_refusal(freq_settings, parent_output) -> Optional[str]:
    """Why a 3D SeeK-path phonon path cannot be written: seekpath is missing
    (the install message), or it fails for this cell (the reason).

    The path is computed from the parent's output (parent_output, its text),
    so without one seekpath is not used; nor with --static-kpath.
    """
    bands = freq_settings.get("bands")
    if (not parent_output or check_seekpath_path is None or not isinstance(bands, dict)
            or not (bands.get("seekpath_full") or bands.get("format") == "seekpath")):
        return None
    with _output_as_file(parent_output) as out_file:
        try:
            check_seekpath_path(out_file)
        except RuntimeError as e:  # d3_kpoints.SeekpathRequired
            return str(e)
    return None


def phonon_dispersion_refusal(dimensionality, freq_settings, parent_output="") -> Optional[str]:
    """Why a phonon-dispersion FREQCALC cannot be written, or None if it can.

    A 3D CRYSTAL takes the 3x3 SCELPHONO matrix and the space group's path.
    A SLAB takes a 2x2 matrix and the in-plane part of its corresponding
    space group's path, read from the parent's output (``parent_output``;
    None when it is not known yet, which skips that check). A POLYMER takes
    one integer and the Gamma-X path along the chain. For a MOLECULE
    CRYSTAL23 stops at SCELPHONO with "SUPERCELL OPTION NOT ALLOWED FOR
    MOLECULES".
    """
    if not isinstance(freq_settings, dict) or not freq_settings.get("dispersion"):
        return None
    dim = str(dimensionality or "CRYSTAL").upper()
    scel = freq_settings.get("scelphono")
    if dim != "MOLECULE" and isinstance(scel, str):
        if not is_auto_supercell(scel):
            try:
                parse_phonon_supercell(scel)
            except ValueError as e:
                return f"SCELPHONO: {e}"
        elif "bands" not in freq_settings:
            return ("SCELPHONO auto computes the supercell from the phonon band path, and this deck "
                    "has no band path (BANDS); give the supercell as n1 n2 n3")
    if dim == "CRYSTAL":
        return _seekpath_refusal(freq_settings, parent_output)
    if dim == "MOLECULE":
        return ("phonon dispersion needs a periodic supercell, and CRYSTAL23 "
                "stops a MOLECULE at SCELPHONO (SUPERCELL OPTION NOT ALLOWED "
                "FOR MOLECULES). Use a FREQ setup without dispersion (e.g. "
                "example_configs/freq_analysis.json) for a molecule.")
    if dim == "SLAB":
        problems = [why for key, why in _SLAB_DISPERSION_UNSUPPORTED.items()
                    if key in freq_settings]
        scel = freq_settings.get("scelphono")
        if (isinstance(scel, (list, tuple)) and len(scel) == 9
                and any(scel[i] for i in (2, 5, 6, 7))):
            problems.append("the SCELPHONO matrix leaves the slab plane (a slab "
                            "takes a 2x2 matrix, manual p.73)")
        if problems:
            return ("this slab phonon dispersion cannot be written: " + "; ".join(problems)
                    + ". Leave those options out (template 6 writes SCELPHONO 2x2 and "
                    "the in-plane BANDS path).")
        if parent_output is not None and slab_corresponding_group(parent_output) is None:
            return ("a slab's phonon band path is the in-plane part of its "
                    "CORRESPONDING SPACE GROUP's path, which CRYSTAL prints in the "
                    "slab's output; there is none here. Make the FREQ deck with "
                    "opt2d12 from the slab's OPT or SP output.")
        return None
    if dim == "POLYMER":
        problems = [why for key, why in _POLYMER_DISPERSION_UNSUPPORTED.items()
                    if key in freq_settings]
        scel = freq_settings.get("scelphono")
        if (isinstance(scel, (list, tuple)) and len(scel) == 9
                and any(scel[i] for i in range(1, 9) if i not in (4, 8))):
            problems.append("the SCELPHONO matrix leaves the chain axis (a polymer "
                            "takes one integer, manual p.73)")
        if problems:
            return ("this polymer phonon dispersion cannot be written: " + "; ".join(problems)
                    + ". Leave those options out (template 6 writes SCELPHONO 2 and "
                    "the Gamma-X path along the chain).")
        return None
    return (f"phonon dispersion is not written for a {dim}: a {dim} dispersion "
            f"deck (SCELPHONO and BANDS take dimension-dependent input, manual "
            f"p.73 and p.233) has not been run on CRYSTAL23. Use a FREQ setup "
            f"without dispersion (e.g. example_configs/freq_analysis.json).")


def gamma_only_phonon_dos(dimensionality, freq_settings):
    """A molecule's phonon DOS: the Gamma-only FREQCALC + PDOS (or INS) the
    manual allows ("The phonon density-of-state can be computed also from a
    Gamma-only calculation", p.236), for the dispersion settings of template 7
    (SCELPHONO + DISPERSION), which CRYSTAL23 stops for a MOLECULE. Measured on
    CRYSTAL23 (ethylene carbonate, HSEsol-3c): FREQCALC + PDOS ran and printed
    the total and atomic PDOS. Anything else is returned unchanged."""
    if (str(dimensionality or "").upper() != "MOLECULE" or not isinstance(freq_settings, dict)
            or not freq_settings.get("dispersion") or "bands" in freq_settings
            or not ("pdos" in freq_settings or "ins" in freq_settings)):
        return freq_settings
    out = {k: v for k, v in freq_settings.items() if k not in ("dispersion", "scelphono")}
    out["mode"] = "GAMMA"
    return out


def _write_phonon_dos(f, freq_settings):
    """FREQCALC's PDOS and INS records (manual pp.236-237)."""
    # Phonon DOS
    if "pdos" in freq_settings:
        pdos_settings = freq_settings["pdos"]
        print("PDOS", file=f)
        # PDOS format: NUMA NBIN (max frequency and number of bins)
        print(f"{pdos_settings.get('max_freq', 2000)} {pdos_settings.get('nbins', 200)}", file=f)
        # LPRO (0 or 1 for projected DOS)
        print(1 if pdos_settings.get("projected", True) else 0, file=f)

    # INS spectrum
    if "ins" in freq_settings:
        ins_settings = freq_settings["ins"]
        print("INS", file=f)
        # INS format: NUMA NBIN (max frequency and number of bins)
        print(f"{ins_settings.get('max_freq', 3000)} {ins_settings.get('nbins', 300)}", file=f)
        # NWTYPE (0, 1, or 2 for neutron cross-section type)
        print(ins_settings.get("neutron_type", 2), file=f)  # 0=coherent, 1=incoherent, 2=both


def polymer_phonon_band_path(band_settings):
    """(records I1 J1, ISS, labels) of a polymer's BANDS path: Gamma-X along the
    chain, as opt2d3 writes a polymer's BAND path (ISS 2, Gamma to 1/2)."""
    return [[0, 1]], 2, ["GAMMA", "X"]


def _slab_band_path(band_settings, space_group, lattice_type, shrink,
                    optimization_section=None):
    """(segments, ISS, labels) of a slab's phonon band path, in 3D integers.

    The path of the corresponding space group cut to the kz = 0 plane, as
    opt2d3 cuts a slab's BAND path (in_plane_labels / in_plane_path).
    """
    from mace.codes.crystal.d3.d3_kpoints import in_plane_path, in_plane_labels

    def label_coords(labels):
        frac, run = [], []
        for label in list(labels) + ["|"]:
            if label != "|":
                run.append(label)
                continue
            if len(run) >= 2:
                frac += get_kpoint_coordinates_from_labels(run, space_group, lattice_type) or []
            run = []
        return frac

    path = band_settings.get("path", [])
    auto = path in ("AUTO", "auto") or band_settings.get("auto_path", False)
    labels = None
    if not auto and isinstance(path, list) and path:
        frac = []
        for seg in path:
            if isinstance(seg, str) and len(seg.split()) == 2:
                frac += label_coords(seg.split())
            elif isinstance(seg, (list, tuple)) and len(seg) == 6:
                frac.append([float(c) / shrink for c in seg])
        frac, _ = in_plane_path(frac)
    elif band_settings.get("seekpath_full") and get_seekpath_full_kpath:
        with _output_as_file(optimization_section) as out_file:
            result = get_seekpath_full_kpath(space_group, lattice_type, out_file, cell="primitive")
            labels = get_seekpath_labels(space_group, lattice_type, out_file) if get_seekpath_labels else None
        frac = result[0] if result else []
        frac, labels = in_plane_path(frac, labels)
    elif band_settings.get("literature_path") and get_literature_kpath_vectors:
        frac = get_literature_kpath_vectors(space_group, lattice_type) or []
        frac, labels = in_plane_path(frac, get_band_path_from_symmetry(space_group, lattice_type))
    else:
        frac = []
    if not frac:
        labels = in_plane_labels(get_band_path_from_symmetry(space_group, lattice_type),
                                 space_group, lattice_type)
        frac = label_coords(labels)
        frac, labels = in_plane_path(frac, labels)
    if not frac:
        frac, labels = [[0.0, 0.0, 0.0, 0.5, 0.0, 0.0]], ["GAMMA", "X"]
    segments, shrink = scale_kpoint_segments(frac, shrink)
    return segments, shrink, labels


def slab_phonon_band_path(band_settings, optimization_section):
    """(4-integer records I1 I2 J1 J2, ISS, labels) of a slab's BANDS path.

    FREQCALC BANDS reads only I1 I2 J1 J2 from each record of a slab
    (measured on CRYSTAL23: 6-integer records ran but went to other k
    points) and takes no labels (INPFREQ FORMAT ERROR). None without the
    corresponding space group in the output.
    """
    group = slab_corresponding_group(optimization_section)
    if group is None:
        return None
    segments, iss, labels = _slab_band_path(band_settings, group[0], group[1],
                                            band_settings.get("shrink", 16) or 16,
                                            optimization_section)
    return [[s[0], s[1], s[3], s[4]] for s in segments], iss, labels


def crystal_system_with_lattice(space_group) -> Optional[str]:
    """``"cubic-F"`` style crystal system for a 3D space group number.

    write_frequency_section reads the lattice centering from the part after
    the dash when there is no CRYSTAL output to read it from (a deck made
    from a CIF); without it every group got the primitive (P) phonon path.
    The letter is the first one of the group's standard Hermann-Mauguin
    symbol, the same letter opt2d12 reads from CRYSTAL's "SPACE GROUP" line.
    """
    try:
        sg = int(space_group)
    except (TypeError, ValueError):
        return None
    systems = ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"),
               (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal"),
               (230, "cubic"))
    system = next((name for top, name in systems if 1 <= sg <= top), None)
    if system is None:
        return None
    try:
        from .d12_constants import SPACEGROUP_SYMBOLS
    except ImportError:
        return system
    symbol = str(SPACEGROUP_SYMBOLS.get(sg, "")).strip()
    return f"{system}-{symbol[0]}" if symbol[:1].isalpha() else system


def write_frequency_section(f, freq_settings, crystal_system: str = None, 
                          space_group: int = None, optimization_section: str = None,
                          dimensionality: str = "CRYSTAL"):
    """
    Write the frequency calculation section of the D12 file
    
    Args:
        f: File handle
        freq_settings: Dictionary with frequency calculation settings
        crystal_system: Crystal system for AUTO path generation
        space_group: Space group number for AUTO path generation
        optimization_section: Optimization output text for structure extraction
    """
    # Check for minimal Raman mode
    if freq_settings.get("minimal_raman", False):
        write_minimal_raman_section(f)
        return

    # Supercell for phonon dispersion.
    # SCELPHONO is a geometry-block keyword (manual sec. 4.21, "Atoms and cell
    # manipulation") and must be written before FREQCALC, which has to be the
    # last keyword of the geometry input block. It is NOT a FREQCALC or
    # DISPERSION sub-keyword.
    if (freq_settings.get("dispersion", False) and "scelphono" in freq_settings
            and is_auto_supercell(freq_settings["scelphono"])):
        # "auto": the rule's matrix for the path this deck's BANDS block writes
        matrix, body = resolve_auto_supercell(freq_settings, crystal_system, space_group,
                                              optimization_section, dimensionality)
        print(f"Phonon supercell (SCELPHONO): auto → "
              f"{describe_supercell(matrix, dimensionality, primitive_atom_count(optimization_section))}")
        _write_scelphono(f, matrix, dimensionality)
        f.write(body)
        return
    if freq_settings.get("dispersion", False) and "scelphono" in freq_settings:
        supercell = freq_settings["scelphono"]
        # a plan or settings file may give the answer as text ("3 3 3")
        _write_scelphono(f, parse_phonon_supercell(supercell) if isinstance(supercell, str) else supercell,
                         dimensionality)
    _write_freqcalc_block(f, freq_settings, crystal_system, space_group, optimization_section, dimensionality)


def _write_scelphono(f, supercell, dimensionality):
    """SCELPHONO and its expansion matrix (manual p.73): 9 reals by rows for a crystal, the in-plane
    2x2 for a slab, one integer for a polymer."""
    print("SCELPHONO", file=f)
    if str(dimensionality).upper() == "POLYMER" and isinstance(supercell, list):
        # A polymer takes one integer, 1 real (manual p.73): the chain-axis factor
        if supercell:
            print(f"{supercell[0]}", file=f)
        supercell = None
    if str(dimensionality).upper() == "SLAB" and isinstance(supercell, list):
        # A slab takes a 2x2 matrix, 4 reals (manual p.73); the 3x3
        # matrix stops CRYSTAL23 after the geometry. Its in-plane part.
        if len(supercell) == 3:
            supercell = [supercell[0], 0, 0, supercell[1]]
        elif len(supercell) == 9:
            supercell = [supercell[0], supercell[1], supercell[3], supercell[4]]
        if len(supercell) == 4:
            print(f"{supercell[0]} {supercell[1]}", file=f)
            print(f"{supercell[2]} {supercell[3]}", file=f)
        supercell = None
    # Expansion matrix E is read by rows: 9 reals for a 3D system
    if isinstance(supercell, list) and len(supercell) == 3:
        # Simple expansion factors [nx, ny, nz] -> diagonal expansion matrix
        for i, n in enumerate(supercell):
            row = [0, 0, 0]
            row[i] = n
            print(" ".join(str(v) for v in row), file=f)
    elif isinstance(supercell, list) and len(supercell) == 9:
        # Full transformation matrix (3x3)
        for i in range(0, 9, 3):
            print(" ".join(str(supercell[j]) for j in range(i, i+3)), file=f)


#: the derivative of a molecule's frequency deck in a point group above 1, unless one was set (round 181:
#: with CRYSTAL's one-sided default the run in the group was up to 15 cm-1 from the run without symmetry,
#: with central differences within 3 cm-1, in real CRYSTAL23 runs of five molecules)
POINT_GROUP_NUMDERIV = 2
POINT_GROUP_NUMDERIV_LINE = ("Frequencies: NUMDERIV 2 (central differences) for a molecule in its point group; set "
                             "`numderiv` in the frequency settings to change it")


def point_group_derivative(freq_settings, dimensionality, point_group):
    """(the frequency settings a deck is written from, the line to print or None).

    A MOLECULE deck in a point group above 1 gets ``numderiv`` 2 when the settings do not name one. A
    ``numderiv`` that is there wins, None included (no keyword: CRYSTAL's default); so does a parent's, which
    the follow-up puts into the settings. Every other deck comes back as it is (a chain's frequency deck is
    always in rod group 1: NewCifToD12.ROD_FREQ_GROUP1)."""
    settings = freq_settings if isinstance(freq_settings, dict) else {}
    try:
        in_group = str(dimensionality).upper() == "MOLECULE" and int(point_group or 1) > 1
    except (TypeError, ValueError):
        in_group = False
    if not in_group or "numderiv" in settings or settings.get("minimal_raman"):
        return freq_settings, None
    return dict(settings, numderiv=POINT_GROUP_NUMDERIV), POINT_GROUP_NUMDERIV_LINE


def _write_freqcalc_block(f, freq_settings, crystal_system, space_group, optimization_section,
                          dimensionality):
    """FREQCALC through ENDFREQ (write_frequency_section, after any SCELPHONO)."""
    print("FREQCALC", file=f)
    
    # Handle restart
    # RESTART allows continuing a terminated frequency calculation from the last computed point
    # Required files: FREQINFO.DAT, fort.20, fort.13, fort.28 (Berry), fort.80 (Wannier)
    # Note: IR intensities (Berry/Wannier) must be present in original calculation,
    #       but CPHF analytical intensities can be added during restart
    if freq_settings.get("restart", False):
        print("RESTART", file=f)
    
    # Pre-optimization if requested
    if freq_settings.get("preoptgeom", False):
        print("PREOPTGEOM", file=f)
        opt_settings = freq_settings.get("optgeom_settings", {})
        if opt_settings.get("fulloptg", False):
            print("FULLOPTG", file=f)
        # Optimization tolerances
        if "toldeg" in opt_settings:
            print("TOLDEG", file=f)
            print(format_crystal_float(opt_settings["toldeg"]), file=f)
        if "toldex" in opt_settings:
            print("TOLDEX", file=f)
            print(format_crystal_float(opt_settings["toldex"]), file=f)
        if "finalrun" in opt_settings:
            print("FINALRUN", file=f)
            print(opt_settings["finalrun"], file=f)
        print("END", file=f)
    
    # Mode analysis
    if freq_settings.get("analysis", False):
        print("ANALYSIS", file=f)
    elif freq_settings.get("noanalysis", False):
        print("NOANALYSIS", file=f)
    
    # Eckart conditions
    if not freq_settings.get("eckart", True):
        print("NOECKART", file=f)

    # Mode calculation selection (IR, RAMAN, IRRAMAN, ALL)
    # This determines which vibrational modes are calculated (separate from intensity calculations)
    # Note: IRRAMAN (both IR and Raman modes) is the default in CRYSTAL23
    mode_selection = freq_settings.get("mode_selection", "default")
    if mode_selection and mode_selection != "default":
        mode_selection = mode_selection.upper()
        if mode_selection in ["IR", "RAMAN", "ALL"]:
            print(mode_selection, file=f)
        # Don't print IRRAMAN explicitly since it's the default
        elif mode_selection == "IRRAMAN":
            pass  # Default behavior, no keyword needed

    # Fragment calculation
    if "fragment" in freq_settings:
        fragment_atoms = freq_settings["fragment"]
        print("FRAGMENT", file=f)
        print(len(fragment_atoms), file=f)
        print(" ".join(str(a) for a in fragment_atoms), file=f)
    
    # Modified isotopes
    if "isotopes" in freq_settings:
        isotopes = freq_settings["isotopes"]
        print("ISOTOPES", file=f)
        print(len(isotopes), file=f)
        for atom_label, mass in isotopes.items():
            print(f"{atom_label} {mass}", file=f)
    
    # Numerical derivative method (skip if minimal_raman is True or numderiv is None)
    if not freq_settings.get("minimal_raman", False):
        numderiv = freq_settings.get("numderiv", None)
        if numderiv is not None:
            print("NUMDERIV", file=f)
            print(numderiv, file=f)
    
    # Step size for numerical derivatives
    if "stepsize" in freq_settings:
        print("STEPSIZE", file=f)
        print(format_crystal_float(freq_settings["stepsize"]), file=f)
    
    # Temperature range
    if "temprange" in freq_settings:
        temprange = freq_settings["temprange"]
        # Handle both tuple and dict formats
        if isinstance(temprange, dict):
            n_temps = temprange.get("n_temps", 20)
            t_min = temprange.get("t_min", 0)
            t_max = temprange.get("t_max", 400)
        else:
            # Assume it's a tuple/list
            try:
                n_temps, t_min, t_max = temprange
            except (ValueError, TypeError):
                # Fallback to defaults if unpacking fails
                n_temps, t_min, t_max = 20, 0, 400
        print("TEMPERAT", file=f)
        print(f"{n_temps} {t_min} {t_max}", file=f)
    
    # Pressure range
    if "pressrange" in freq_settings:
        pressrange = freq_settings["pressrange"]
        # Handle both tuple and dict formats
        if isinstance(pressrange, dict):
            n_press = pressrange.get("n_press", 20)
            p_min = pressrange.get("p_min", 0)
            p_max = pressrange.get("p_max", 10)
        else:
            # Assume it's a tuple/list
            try:
                n_press, p_min, p_max = pressrange
            except (ValueError, TypeError):
                # Fallback to defaults if unpacking fails
                n_press, p_min, p_max = 20, 0, 10
        print("PRESSURE", file=f)
        print(f"{n_press} {p_min} {p_max}", file=f)
    
    # Neglect lowest frequencies
    if "neglectfreq" in freq_settings:
        print("NEGLEFRE", file=f)
        print(freq_settings["neglectfreq"], file=f)
    
    # Multitask for HPC
    if "multitask" in freq_settings:
        print("MULTITASK", file=f)
        print(freq_settings["multitask"], file=f)
    
    # Mode printing
    if not freq_settings.get("print_modes", True):
        print("NOMODES", file=f)
    
    # Frequency scaling
    if "freqscale" in freq_settings:
        print("FREQSCAL", file=f)
        print(format_crystal_float(freq_settings["freqscale"]), file=f)
    
    # Chi2 tensor for Raman LO modes
    if "chi2tensor" in freq_settings:
        tensor = freq_settings["chi2tensor"]
        print("CHI2TENS", file=f)
        # Print 3x9 tensor (27 values)
        for i in range(0, 27, 9):
            tensor_str = " ".join(format_crystal_float(v) for v in tensor[i:i+9])
            print(tensor_str, file=f)
    
    # Determine if we need CPHF and where to place it
    has_intensities = freq_settings.get("intensities", False)
    has_raman = freq_settings.get("raman", False)
    # INTRAMAN must always be used together with INTENS, so asking for Raman
    # intensities implies INTENS - never NOINTENS
    if has_raman:
        has_intensities = True
    ir_method = freq_settings.get("ir_method", "BERRY").upper()
    needs_cphf = (has_intensities and ir_method == "CPHF") or has_raman

    # IR intensities
    if has_intensities:
        print("INTENS", file=f)

        # If INTRAMAN is present, don't add any IR intensity method here
        # INTRAMAN will handle INTCPHF after itself
        if not has_raman:
            if ir_method == "WANNIER":
                print("INTLOC", file=f)

                # Wannier function settings
                if freq_settings.get("relocalize_wannier", False):
                    print("DIPOMOME", file=f)
                    print("RELOCAL", file=f)
                    print("END", file=f)
            elif ir_method == "CPHF":
                print("INTCPHF", file=f)
                # CPHF settings block
                cphf_settings = freq_settings.get("cphf_settings", {})
                if "fmixing" in cphf_settings:
                    print("FMIXING", file=f)
                    print(cphf_settings["fmixing"], file=f)
                if "tolalpha" in cphf_settings:
                    print("TOLALPHA", file=f)
                    print(cphf_settings["tolalpha"], file=f)
                if "maxcycle" in cphf_settings:
                    print("MAXCYCLE", file=f)
                    print(cphf_settings["maxcycle"], file=f)
                print("ENDCPHF", file=f)
            # else: default is Berry phase (INTPOL), no keyword needed

        # Born tensor normalization
        if freq_settings.get("born_tensor_norm", False):
            print("NORMBORN", file=f)

        # Dielectric tensor or constant for LO/TO splitting (required for IRSPEC)
        if "dielectric_tensor" in freq_settings:
            tensor = freq_settings["dielectric_tensor"]
            print("DIELTENS", file=f)
            # Print 3x3 tensor (9 values)
            tensor_str = " ".join(format_crystal_float(v) for v in tensor[:9])
            print(tensor_str, file=f)
        elif "dielectric_constant" in freq_settings:
            print("DIELISO", file=f)
            print(format_crystal_float(freq_settings["dielectric_constant"]), file=f)
    else:
        print("NOINTENS", file=f)

    # Raman intensities
    if has_raman:
        print("INTRAMAN", file=f)

        # INTCPHF must come after INTRAMAN (required by CRYSTAL)
        if needs_cphf:
            print("INTCPHF", file=f)
            # CPHF settings
            cphf_settings = freq_settings.get("cphf_settings", {})
            # Use Raman-specific settings if available, otherwise fallback to regular settings
            if "fmixing2" in cphf_settings:
                print("FMIXING2", file=f)
                print(cphf_settings["fmixing2"], file=f)
            elif "fmixing" in cphf_settings:
                print("FMIXING", file=f)
                print(cphf_settings["fmixing"], file=f)

            if "tolgamma" in cphf_settings:
                print("TOLGAMMA", file=f)
                print(cphf_settings["tolgamma"], file=f)
            elif "tolalpha" in cphf_settings:
                print("TOLALPHA", file=f)
                print(cphf_settings["tolalpha"], file=f)

            if "maxcycle2" in cphf_settings:
                print("MAXCYCLE2", file=f)
                print(cphf_settings["maxcycle2"], file=f)
            elif "maxcycle" in cphf_settings:
                print("MAXCYCLE", file=f)
                print(cphf_settings["maxcycle"], file=f)

            print("ENDCPHF", file=f)
        
        # Experimental conditions
        if "ramanexp" in freq_settings:
            temp, laser_nm = freq_settings["ramanexp"]
            print("RAMANEXP", file=f)
            print(f"{temp} {laser_nm}", file=f)
        
        # Other Raman options
        if freq_settings.get("norenorm", False):
            print("NORENORM", file=f)
        if freq_settings.get("tensonly", False):
            print("TENSONLY", file=f)
    
    # Combination modes
    if "combmode" in freq_settings:
        print("COMBMODE", file=f)
        mode_type = freq_settings["combmode"].upper()
        if mode_type in ["IR", "RAMAN", "ALL"]:
            print(mode_type, file=f)
        # IRRAMAN is default, no keyword needed
        
        # Frequency range for combination modes
        if "combmode_range" in freq_settings:
            print("FREQRANGE", file=f)
            fmin, fmax = freq_settings["combmode_range"]
            print(f"{fmin} {fmax}", file=f)
        print("END", file=f)
    
    # Mode scanning
    if "scanmode" in freq_settings:
        scan_settings = freq_settings["scanmode"]
        modes = scan_settings.get("modes", [])
        if modes:
            print("SCANMODE", file=f)
            scan_range = scan_settings.get("range", (-10, 10, 0.2))
            print(f"{len(modes)} {scan_range[0]} {scan_range[1]} {scan_range[2]}", file=f)
            print(" ".join(str(m) for m in modes), file=f)
    
    # Phonon dispersion
    if freq_settings.get("dispersion", False):
        print("DISPERSION", file=f)
        
        # Supercell for phonon calculation is written with SCELPHONO in the
        # geometry block, before FREQCALC - not here

        # Fourier interpolation
        if "interphess" in freq_settings:
            interp = freq_settings["interphess"]
            print("INTERPHESS", file=f)
            l_params = interp.get("expand", [2, 2, 2])
            print(" ".join(str(l) for l in l_params[:3]), file=f)
            print(interp.get("print", 0), file=f)
        
        # Wang correction for polar materials
        if "wang" in freq_settings:
            wang_tensor = freq_settings["wang"]
            print("WANG", file=f)
            tensor_str = " ".join(format_crystal_float(v) for v in wang_tensor[:9])
            print(tensor_str, file=f)
        
        # Band structure
        if "bands" in freq_settings:
            band_settings = freq_settings["bands"]

            # The ISS (shrink) value can be recomputed while the path is resolved
            # below: scale_kpoint_segments returns a new shrink, and label mode
            # forces shrink=0. Defer writing the BANDS header until after the path
            # is resolved so the written ISS matches the emitted segments.
            # (Previously the header was written here with the pre-resolution
            # shrink, so label paths emitted ISS=16 followed by "G X" labels and
            # coordinate paths emitted a stale ISS — both misread by CRYSTAL.)
            shrink = band_settings.get("shrink", 16)
            npoints = band_settings.get("npoints", 100)

            slab_path = (slab_phonon_band_path(band_settings, optimization_section)
                         if str(dimensionality).upper() == "SLAB" else
                         polymer_phonon_band_path(band_settings)
                         if str(dimensionality).upper() == "POLYMER" else None)
            if slab_path is not None:
                records, iss, labels = slab_path
                band_settings["path_labels"] = labels
                print("BANDS", file=f)
                print(f"{iss} {npoints}", file=f)
                print(len(records), file=f)
                for rec in records:
                    print(" ".join(str(c) for c in rec), file=f)
            else:
                # Get path
                path = band_settings.get("path", [])
            
                # Handle AUTO path generation or path == "auto"
                if path == "AUTO" or path == "auto" or band_settings.get("auto_path", False):
                    # Initialize default lattice type
                    lattice_type = "P"  # Default
                
                    # Extract space group and lattice type from optimization section if available
                    import re
                    if optimization_section:
                        # Find space group number
                        sg_match = re.search(r'SPACE GROUP.*?NUMBER:\s*(\d+)', optimization_section)
                        if sg_match:
                            space_group = int(sg_match.group(1))
                    
                        # Find lattice type from space group symbol
                        sg_symbol_match = re.search(r'SPACE GROUP.*?:\s+([A-Z]\s*[\-/0-9\s]*[A-Z0-9]*)', optimization_section)
                        if sg_symbol_match:
                            symbol = sg_symbol_match.group(1).strip()
                            if symbol:
                                lattice_type = symbol[0]
                    else:
                        # Try to extract from crystal_system if available
                        if crystal_system and "-" in crystal_system:
                            # Extract lattice type from crystal_system like "cubic-F"
                            lattice_type = crystal_system.split("-")[1]
                
                    # Get format type from band settings
                    format_type = band_settings.get("format", "labels")
                    path_method = band_settings.get("path_method", "labels")
                
                    # For vector-based paths, we need to handle them differently
                    if format_type == "vectors" or path_method == "coordinates":
                        # Get the fractional k-point segments
                        if band_settings.get("seekpath_full", False) and get_seekpath_full_kpath:
                            # SeeK-path full path
                            with _output_as_file(optimization_section) as out_file:
                                result = get_seekpath_full_kpath(space_group, lattice_type, out_file, cell="primitive")
                                # Get seekpath labels if available
                                path_labels = (get_seekpath_labels(space_group, lattice_type, out_file)
                                               if get_seekpath_labels else None)
                            if result:
                                frac_segments, kpath_info = result
                                # The seekpath library's points are exact at its
                                # own ISS (chosen so lattice-dependent points
                                # fit fort.25); start from that, as opt2d3 does,
                                # not from the band shrink.
                                if (kpath_info.get("source") in ("seekpath_library", "seekpath_data_parametric")
                                        and "shrink_factor" in kpath_info):
                                    shrink = kpath_info["shrink_factor"]
                                # Store k-path source info
                                if kpath_info.get("source") == "literature":
                                    band_settings["kpath_source"] = "literature"
                                elif kpath_info.get("source") == "default":
                                    band_settings["kpath_source"] = "default"
                                elif kpath_info.get("has_inversion"):
                                    band_settings["kpath_source"] = "seekpath_inv"
                                else:
                                    band_settings["kpath_source"] = "seekpath_noinv"
                            if get_seekpath_labels:
                                band_settings["path_labels"] = path_labels
                        elif band_settings.get("literature_path", False) and get_literature_kpath_vectors:
                            # Literature path vectors
                            frac_segments = get_literature_kpath_vectors(space_group, lattice_type)
                            band_settings["kpath_source"] = "literature"
                            # Get standard labels for literature path
                            path_labels = get_band_path_from_symmetry(space_group, lattice_type)
                            band_settings["path_labels"] = path_labels
                        else:
                            # Standard path vectors
                            band_settings["kpath_source"] = "default"
                            path_labels = get_band_path_from_symmetry(space_group, lattice_type)
                            frac_segments = get_kpoint_coordinates_from_labels(path_labels, space_group, lattice_type)
                            band_settings["path_labels"] = path_labels
                    
                        if frac_segments and scale_kpoint_segments:
                            # Scale fractional coordinates by shrink factor
                            path, shrink = scale_kpoint_segments(frac_segments, shrink)
                        else:
                            # Fallback to manual scaling
                            path = []
                            for seg in frac_segments:
                                int_seg = [
                                    int(seg[0] * shrink), int(seg[1] * shrink), int(seg[2] * shrink),
                                    int(seg[3] * shrink), int(seg[4] * shrink), int(seg[5] * shrink)
                                ]
                                path.append(int_seg)
                    else:
                        # Label-based path. FREQCALC BANDS takes integer records: CRYSTAL23 stopped the label
                        # records ("X GAMMA" ...) of diamond's default path with "INPFREQ **** FORMAT ERROR IN
                        # FREQCALC INPUT DECK" (measured on HPCC for the 1.1.6 example suite), as it does a
                        # slab's. The labels name the path in the title; the records are their coordinates.
                        band_settings["kpath_source"] = "default"
                        path_labels = get_band_path_from_symmetry(space_group, lattice_type)
                        frac_segments = (get_kpoint_coordinates_from_labels(path_labels, space_group, lattice_type)
                                         if get_kpoint_coordinates_from_labels else None)
                        if frac_segments and scale_kpoint_segments:
                            path, shrink = scale_kpoint_segments(frac_segments, shrink)
                            band_settings["path_labels"] = path_labels
                        else:
                            frac_segments = None

                        # Validate k-point labels for CRYSTAL23 compatibility
                        if frac_segments:
                            pass
                        elif validate_kpoint_labels_for_crystal23:
                            labels_valid, validated_path = validate_kpoint_labels_for_crystal23(path_labels, space_group, lattice_type)

                            if not labels_valid:
                                print("Warning: Some k-point labels are invalid for CRYSTAL23. Switching to coordinate mode for phonon bands.")
                                # Switch to coordinate mode
                                if get_kpoint_coordinates_from_labels:
                                    frac_segments = get_kpoint_coordinates_from_labels(path_labels, space_group, lattice_type)
                                    if frac_segments and scale_kpoint_segments:
                                        path, shrink = scale_kpoint_segments(frac_segments, 16)  # Use default shrink=16 for coordinates
                                        band_settings["path_labels"] = path_labels  # Keep original for title
                                    else:
                                        # Fallback
                                        path = [[0, 0, 0, 1, 0, 0]]
                                        shrink = 16
                                else:
                                    # Fallback if coordinate conversion fails
                                    path = []
                                    for i in range(len(validated_path) - 1):
                                        path.append(f"{validated_path[i]} {validated_path[i+1]}")
                                    shrink = 0
                            else:
                                # Use validated labels
                                path = []
                                for i in range(len(validated_path) - 1):
                                    if validated_path[i] == "|":
                                        continue
                                    j = i + 1
                                    while j < len(validated_path) and validated_path[j] == "|":
                                        j += 1
                                    if j < len(validated_path):
                                        path.append(f"{validated_path[i]} {validated_path[j]}")
                                shrink = 0
                                band_settings["path_labels"] = validated_path
                        else:
                            # Fallback if validation function not available
                            path = []
                            for i in range(len(path_labels) - 1):
                                path.append(f"{path_labels[i]} {path_labels[i+1]}")
                            shrink = 0
                            band_settings["path_labels"] = path_labels
            
                # Path and final shrink (ISS) are now resolved — write the BANDS
                # header (keyword, then "ISS NSUB") before the segment count.
                print("BANDS", file=f)
                print(f"{shrink} {npoints}", file=f)

                # Second line: NLINE (number of lines/segments)
                if isinstance(path, list):
                    print(len(path), file=f)
                else:
                    # Fallback for unexpected path type
                    print(1, file=f)
                    path = [[0, 0, 0, 1, 0, 0]]  # Default segment
            
                # Then the path segments
                if band_settings.get("mixed_path", False):
                    # Handle mixed label/coordinate segments
                    for segment in path:
                        if isinstance(segment, str):
                            # Label segment
                            print(segment, file=f)
                        elif isinstance(segment, (list, tuple)) and len(segment) == 2:
                            # Coordinate segment - scale by shrink if needed
                            if all(isinstance(coord, (list, tuple)) for coord in segment):
                                # Format: [[x1,y1,z1], [x2,y2,z2]]
                                start, end = segment
                                if shrink > 0:
                                    # Scale fractional to integer coordinates
                                    print(f"{int(start[0]*shrink)} {int(start[1]*shrink)} {int(start[2]*shrink)} "
                                          f"{int(end[0]*shrink)} {int(end[1]*shrink)} {int(end[2]*shrink)}", file=f)
                                else:
                                    # Keep as fractional
                                    print(f"{start[0]} {start[1]} {start[2]} {end[0]} {end[1]} {end[2]}", file=f)
                            else:
                                # Direct coordinate list
                                print(" ".join(str(coord) for coord in segment), file=f)
                        else:
                            # Fallback
                            print("G X", file=f)
                elif shrink == 0:
                    # ISS=0: Use high-symmetry labels
                    for segment in path:
                        if isinstance(segment, str) and len(segment) >= 2:
                            # Labels like "G X" or "GM"
                            print(segment, file=f)
                        else:
                            print("G X", file=f)  # Default fallback
                else:
                    # ISS>0: Use integer coordinates
                    for segment in path:
                        if isinstance(segment, (list, tuple)) and len(segment) == 6:
                            # Direct format: 6 coordinates on one line
                            print(" ".join(str(coord) for coord in segment), file=f)
                        elif isinstance(segment, (list, tuple)) and len(segment) == 2:
                            # Tuple format: ((x1,y1,z1), (x2,y2,z2))
                            start, end = segment
                            print(f"{start[0]} {start[1]} {start[2]} {end[0]} {end[1]} {end[2]}", file=f)
                        else:
                            # Default path segment
                            print("0 0 0 1 0 0", file=f)
        
        _write_phonon_dos(f, freq_settings)
    elif "pdos" in freq_settings or "ins" in freq_settings:
        # a Gamma-only phonon DOS (manual p.236), as gamma_only_phonon_dos makes it for a molecule
        _write_phonon_dos(f, freq_settings)
    
    # Anisotropic displacement parameters
    if "adp" in freq_settings:
        adp_settings = freq_settings["adp"]
        print("ADP", file=f)
        print(f"{adp_settings.get('type', 0)} {adp_settings.get('neglect', 0)}", file=f)
    
    # IR spectrum generation
    if freq_settings.get("irspec", False):
        # A dielectric tensor/constant is optional: without one CRYSTAL still
        # computes the raw absorption spectrum and writes IRSPEC.DAT. Only the
        # reflectance spectrum, refractive index and dielectric function need
        # DIELTENS/DIELISO.
        has_dielectric = ("dielectric_tensor" in freq_settings or
                         "dielectric_constant" in freq_settings)

        if not has_dielectric:
            if not has_intensities:
                print("Warning: IRSPEC requires IR intensities - set intensities=True so INTENS is written")
            print("Note: no DIELTENS/DIELISO given - only the raw absorption spectrum will be computed")
            if freq_settings.get("spec_refrind", False) or freq_settings.get("spec_dielfun", False):
                print("      REFRIND/DIELFUN produce no output without a dielectric tensor or constant")

        print("IRSPEC", file=f)

        # Spectrum settings
        if "spec_range" in freq_settings:
            print("RANGE", file=f)
            print(f"{freq_settings['spec_range'][0]} {freq_settings['spec_range'][1]}", file=f)
        if "spec_step" in freq_settings:
            print("LENSTEP", file=f)
            print(format_crystal_float(freq_settings["spec_step"]), file=f)
        if "spec_dampfac" in freq_settings:
            print("DAMPFAC", file=f)
            print(format_crystal_float(freq_settings["spec_dampfac"]), file=f)
        if freq_settings.get("spec_gaussian", False):
            print("GAUSS", file=f)
        if "spec_angle" in freq_settings:
            print("ANGLE", file=f)
            print(format_crystal_float(freq_settings["spec_angle"]), file=f)
        if freq_settings.get("spec_refrind", False):
            print("REFRIND", file=f)
        if freq_settings.get("spec_dielfun", False):
            print("DIELFUN", file=f)

        print("END", file=f)
    
    # Raman spectrum generation
    if freq_settings.get("ramspec", False):
        # RAMSPEC needs Raman intensities (INTENS with the INTRAMAN option)
        if not has_raman:
            print("Warning: RAMSPEC requires Raman intensities - set raman=True so INTRAMAN is written")

        print("RAMSPEC", file=f)
        
        # Spectrum settings
        if "spec_range" in freq_settings:
            print("RANGE", file=f)
            print(f"{freq_settings['spec_range'][0]} {freq_settings['spec_range'][1]}", file=f)
        if "spec_step" in freq_settings:
            print("LENSTEP", file=f)
            print(format_crystal_float(freq_settings["spec_step"]), file=f)
        if "raman_voigt" in freq_settings:
            print("VOIGT", file=f)
            print(format_crystal_float(freq_settings["raman_voigt"]), file=f)
        elif "spec_voigt" in freq_settings:
            print("VOIGT", file=f)
            print(format_crystal_float(freq_settings["spec_voigt"]), file=f)
        if "raman_dampfac" in freq_settings:
            print("DAMPFAC", file=f)
            print(format_crystal_float(freq_settings["raman_dampfac"]), file=f)
        elif "spec_dampfac" in freq_settings:
            print("DAMPFAC", file=f)
            print(format_crystal_float(freq_settings["spec_dampfac"]), file=f)
        
        print("END", file=f)
    
    # Thermodynamic calculations
    if freq_settings.get("thermo", False):
        print("THERMO", file=f)
        
        # Thermodynamic settings
        if "thermo_type" in freq_settings:
            # Options: MOLECULE, LINEAR, CRYSTAL
            print(freq_settings["thermo_type"], file=f)
        
        # Temperature for calculation
        if "temperature" in freq_settings and "temprange" not in freq_settings:
            print("TEMP", file=f)
            print(format_crystal_float(freq_settings["temperature"]), file=f)
        
        # Pressure for calculation
        if "pressure" in freq_settings and "pressrange" not in freq_settings:
            print("PRES", file=f)
            print(format_crystal_float(freq_settings["pressure"]), file=f)
        
        print("END", file=f)
    
    # Anharmonic options
    if "anhapes" in freq_settings:
        anhapes = freq_settings["anhapes"]
        print("ANHAPES", file=f)
        print(len(anhapes["modes"]), file=f)
        print(" ".join(str(m) for m in anhapes["modes"]), file=f)
        print(anhapes.get("scheme", 0), file=f)
        if "step" in anhapes:
            print(format_crystal_float(anhapes["step"]), file=f)
    
    if "vscf" in freq_settings:
        vscf = freq_settings["vscf"]
        print("VSCF", file=f)
        if "tolerance" in vscf:
            print("TOLSCF", file=f)
            print(format_crystal_float(vscf["tolerance"]), file=f)
        if "mixing" in vscf:
            print("MIXING", file=f)
            print(format_crystal_float(vscf["mixing"]), file=f)
        print("END", file=f)
    
    if "vci" in freq_settings:
        vci = freq_settings["vci"]
        print("VCI", file=f)
        print(vci.get("quanta", 4), file=f)
        print(vci.get("modes", 10), file=f)
        print(vci.get("guess", 0), file=f)
    
    # High-symmetry only or special modes
    if freq_settings.get("nomodes", False):
        print("NOMODES", file=f)
    
    # End FREQCALC
    print("ENDFREQ", file=f)


def write_anharm_section(f, anharm_settings):
    """
    Write anharmonic X-H stretching section (outside FREQCALC)
    
    Args:
        f: File handle
        anharm_settings: Dictionary with anharmonic settings
            - atom_label: int - Label of H/D atom to displace
            - points: int - Number of points (7 or 26, default 7)
            - isotopes: dict - Modified isotope masses {atom_label: mass}
            - keepsymm: bool - Keep symmetry by moving all equivalent atoms
            - noguess: bool - Use atomic densities as SCF guess at each point
    """
    print("ANHARM", file=f)
    print(anharm_settings["atom_label"], file=f)
    
    # Modified isotopes
    if "isotopes" in anharm_settings:
        isotopes = anharm_settings["isotopes"]
        print("ISOTOPES", file=f)
        print(len(isotopes), file=f)
        for atom_label, mass in isotopes.items():
            print(f"{atom_label} {mass}", file=f)
    
    # Keep symmetry
    if anharm_settings.get("keepsymm", False):
        print("KEEPSYMM", file=f)
    
    # SCF guess
    if anharm_settings.get("noguess", False):
        print("NOGUESS", file=f)
    
    # Number of points
    if anharm_settings.get("points", 7) == 26:
        print("POINTS26", file=f)
    
    print("END", file=f)


def format_crystal_float(value):
    """
    Format a float value for CRYSTAL input according to its specific rules.
    CRYSTAL requires scientific notation for values outside certain ranges.
    
    For TOLDEG/TOLDEX in optimization, values like 0.00003 should be written
    as decimal notation, not scientific notation.
    """
    if abs(value) < 1e-10:
        return "0.0"
    elif 0.00001 <= abs(value) < 10000:  # Changed threshold from 0.0001 to 0.00001
        # For values in this range, use regular decimal notation
        # Ensure we don't accidentally use scientific notation for small values
        formatted = f"{value:.8f}".rstrip('0').rstrip('.')
        # Double-check it's not in scientific notation
        if 'e' in formatted.lower():
            # This shouldn't happen in this range, but just in case
            formatted = f"{value:.10f}".rstrip('0').rstrip('.')
        return formatted
    else:
        # For very small or large values, use scientific notation
        return f"{value:.6E}"


def get_high_symmetry_points(space_group, bravais):
    """
    Get default high-symmetry points based on space group and Bravais lattice.
    This is a placeholder function - you would need to implement the logic
    based on crystallographic tables.
    """
    # This is a simplified version - real implementation would use proper
    # crystallographic data
    if bravais in ["C", "F", "I"]:
        # Cubic systems
        return [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],  # Γ → X
            [0.5, 0.0, 0.0, 0.5, 0.5, 0.0],  # X → M
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],  # M → Γ
        ]
    else:
        # Default for other systems
        return [
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],  # Γ → X
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],  # X → Γ
        ]


# Expose the real questionnaire signature/docstring through the back-controller
# wrapper (which takes *args/**kwargs). update_wrapper sets __wrapped__ so
# inspect.signature/help resolve to the _impl, while the curated `assigned` keeps
# the public __name__ (we deliberately do NOT copy the private _impl name).
functools.update_wrapper(get_frequency_configuration, _get_frequency_configuration_impl,
                         assigned=("__doc__", "__annotations__"), updated=())

# For backwards compatibility, export the main function
get_frequency_settings = get_frequency_configuration