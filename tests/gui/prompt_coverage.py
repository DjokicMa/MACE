"""The CLI questions Setup has no answer rule for, and why.

Every question cli_prompts.py finds in the sources of the CLIs Setup runs must either
match a Setup regex (setup.known_questions(mode) or a field's rules) or be listed here,
keyed by (file name, a stable piece of the question's text as cli_prompts renders it,
f-string fields as "X"), with one of these reasons:

* NOT_REACHABLE_FROM_SETUP: Setup's runs never get there (a flag Setup always passes,
  an answer Setup never gives, a function nothing on Setup's routes calls, a question
  only asked at a terminal: Setup's stdin is never one);
* NO_DEFAULT_SETUP_STOPS: reachable, but Enter keeps nothing (a path, a point, an
  atom): the run stops there and names the question (setup.py, after KNOWN_QUESTIONS);
* AFTER_A_STOP: reachable only by answering a NO_DEFAULT_SETUP_STOPS question first.

test_setup_prompts.py checks the sources against Setup's regexes and this list.
"""
NOT_REACHABLE = "NOT_REACHABLE_FROM_SETUP"
NO_DEFAULT = "NO_DEFAULT_SETUP_STOPS"
AFTER_A_STOP = "AFTER_A_STOP"

UNANSWERED = {
    # ---------------------------------------------------------------- not reachable from Setup
    # cif2d12 (NewCifToD12.py)
    ("NewCifToD12.py", "Select method (default"): (NOT_REACHABLE, "select_method(): not called (the menus are d12_interactive's)"),
    ("NewCifToD12.py", "Select X (default"): (NOT_REACHABLE, "select_dft_functional(): not called"),
    # opt2d12 (CRYSTALOptToD12.py): Setup passes one --out-file and --calc-type, no --config-file, and stdin is not a terminal
    ("CRYSTALOptToD12.py", "Apply these settings from config file?"): (NOT_REACHABLE, "--config-file only, and only at a terminal"),
    ("CRYSTALOptToD12.py", "Enter CRYSTAL output file path"): (NOT_REACHABLE, "several/no --out-file only (Setup passes one)"),
    ("CRYSTALOptToD12.py", "Apply to all X files?"): (NOT_REACHABLE, "several files with --config-file only"),
    ("CRYSTALOptToD12.py", "Use shared settings for all files?"): (NOT_REACHABLE, "several files only"),
    ("CRYSTALOptToD12.py", "is not empty. Write the set into it?"): (NOT_REACHABLE, "PHONOPY into a set folder that has files: Setup's run writes into a fresh --output-dir, and its saved command passes --yes (refused with a message, never asked)"),
    ("CRYSTALOptToD12.py", "SMEAR width in hartree for this SOC deck"): (NOT_REACHABLE, "SOC deck from a metallic-looking parent: asked only at a terminal"),
    # d12_interactive.py
    ("d12_interactive.py", "TOLINTEG [X]"): (NOT_REACHABLE, "configure_tolerances_with_defaults(): not called"),
    ("d12_interactive.py", "TOLDEE [X]"): (NOT_REACHABLE, "configure_tolerances_with_defaults(): not called"),
    ("d12_interactive.py", "Enter temperature in Kelvin"): (NOT_REACHABLE, "smearing width option 2: the smear_width field always chooses Custom value"),
    ("d12_interactive.py", "Use these exact settings for the new calculation?"): (NOT_REACHABLE, "cif2d12: opt2d12's follow-up only (a gate there)"),
    ("d12_interactive.py", "Keep the basis set from the original D12?"): (NOT_REACHABLE, "cif2d12: opt2d12's follow-up only (a field there)"),
    ("d12_interactive.py", "Use these extracted settings as baseline for shared configuration?"): (NOT_REACHABLE, "shared mode: several files only"),
    ("d12_interactive.py", "Change optimization settings?"): (NOT_REACHABLE, "shared mode: several files only"),
    ("d12_interactive.py", "Change method/functional?"): (NOT_REACHABLE, "shared mode: several files only"),
    ("d12_interactive.py", "Change basis set?"): (NOT_REACHABLE, "shared mode: several files only"),
    ("d12_interactive.py", "Change DFT grid?"): (NOT_REACHABLE, "shared mode: several files only"),
    ("d12_interactive.py", "Change tolerances?"): (NOT_REACHABLE, "shared mode: several files only"),
    ("d12_interactive.py", "Change advanced electronic and convergence settings?"): (NOT_REACHABLE, "shared mode: several files only"),
    ("d12_interactive.py", "Use these current advanced settings?"): (NOT_REACHABLE, "show_current=True: no caller passes it"),
    ("d12_interactive.py", "Use these default advanced settings?"): (NOT_REACHABLE, "opt2d12: get_calculation_options_new() is cif2d12's (a gate there)"),
    ("d12_interactive.py", "Enter another functional, 'm' to choose"): (NOT_REACHABLE, "cif2d12: no parent functional to replace (opt2d12 knows it)"),
    ("d12_interactive.py", "Select calculation type (default"): (NOT_REACHABLE, "opt2d12: Setup passes --calc-type (cif2d12: a field)"),
    ("d12_interactive.py", "Do you want to use these default settings?"): (NOT_REACHABLE, "opt2d12: cif2d12's questions (a gate there)"),
    ("d12_interactive.py", "Select system dimensionality (default"): (NOT_REACHABLE, "opt2d12: cif2d12's questions (a field there)"),
    ("d12_interactive.py", "Use these default symmetry settings?"): (NOT_REACHABLE, "opt2d12: shared mode only (cif2d12: a gate)"),
    ("d12_interactive.py", "Select symmetry handling (default"): (NOT_REACHABLE, "opt2d12: shared mode only (cif2d12: a field)"),
    ("d12_interactive.py", "Atom writing options (default"): (NOT_REACHABLE, "opt2d12: shared mode only (cif2d12: a row)"),
    ("d12_interactive.py", "Validate symmetry operations?"): (NOT_REACHABLE, "opt2d12: shared mode only (cif2d12: a row)"),
    ("d12_interactive.py", "Trigonal axes preference (default"): (NOT_REACHABLE, "opt2d12: shared mode only (cif2d12: a row)"),
    ("d12_interactive.py", "Select origin choice (default"): (NOT_REACHABLE, "opt2d12: shared mode only (cif2d12: a row)"),
    ("d12_interactive.py", "Non-standard setting (default"): (NOT_REACHABLE, "opt2d12: asked for a CIF only (cif2d12: a row; mace convert's REFUSE answer: test_fix_p456k_symmetry.py)"),
    ("d12_interactive.py", "Setting the CIF's coordinates are in [as the file says]"): (NOT_REACHABLE, "opt2d12: asked for a CIF only (cif2d12: a row)"),
    ("d12_interactive.py", "Symmetry of the molecule (default"): (NOT_REACHABLE, "opt2d12: asked for a structure file only (cif2d12: a row)"),
    ("d12_interactive.py", "Point group number (1-47)"): (NOT_REACHABLE, "opt2d12: asked for a structure file only (cif2d12: a row)"),
    ("d12_interactive.py", "Symmetry of the chain (default"): (NOT_REACHABLE, "opt2d12: asked for a structure file only (cif2d12: a row)"),
    ("d12_interactive.py", "Rod group number (1-99)"): (NOT_REACHABLE, "opt2d12: asked for a structure file only (cif2d12: a row)"),
    # interactive_d12_configuration() and what only it calls: not called by either CLI
    ("d12_interactive.py", "Configure print options?"): (NOT_REACHABLE, "interactive_d12_configuration(): not called"),
    ("d12_interactive.py", "Enter choices (e.g., 1 3 5)"): (NOT_REACHABLE, "configure_print_options(): only from interactive_d12_configuration()"),
    ("d12_interactive.py", "Add ghost atoms?"): (NOT_REACHABLE, "interactive_d12_configuration(): not called"),
    ("d12_interactive.py", "Apply external pressure?"): (NOT_REACHABLE, "interactive_d12_configuration(): not called"),
    ("d12_interactive.py", "Save these options to file?"): (NOT_REACHABLE, "interactive_d12_configuration(): not called"),
    ("d12_interactive.py", "Enter filename (default: d12_options.json)"): (NOT_REACHABLE, "interactive_d12_configuration(): not called"),
    ("d12_interactive.py", "Ghost atom configuration"): (NOT_REACHABLE, "configure_ghost_atoms(): only from interactive_d12_configuration()"),
    ("d12_interactive.py", "Distance above surface"): (NOT_REACHABLE, "configure_ghost_atoms(): only from interactive_d12_configuration()"),
    ("d12_interactive.py", "Position (x y z)"): (NOT_REACHABLE, "configure_ghost_atoms(): only from interactive_d12_configuration()"),
    ("d12_interactive.py", "Atom numbers to convert"): (NOT_REACHABLE, "configure_ghost_atoms(): only from interactive_d12_configuration()"),
    ("d12_interactive.py", "Pressure in GPa"): (NOT_REACHABLE, "configure_external_pressure(): only from interactive_d12_configuration()"),
    # CRY-KW1: each question is a row on its own route; the other route shares the file but never asks it
    ("d12_interactive.py", "Restart from parent density (GUESSP)?"): (NOT_REACHABLE, "cif2d12: get_calculation_options_from_current() is opt2d12's (its guessp_restart row answers it there)"),
    ("d12_constants.py", "k-point mesh (SHRINK): auto"): (NOT_REACHABLE, "opt2d12: ask_k_mesh() is called by convert's get_calculation_options_new() only (its k_mesh row answers it there)"),
    # d12_calc_basic.py
    ("d12_calc_basic.py", "Use tight convergence for SP calculation?"): (NOT_REACHABLE, "configure_single_point(): imported, not called"),
    ("d12_calc_basic.py", "Continue with geometry optimization?"): (NOT_REACHABLE, "is_already_optimized=True: no caller passes it"),
    # d12_constants.py: superseded by d12_interactive's *_with_defaults wrappers
    ("d12_constants.py", "Select SCF mixing scheme"): (NOT_REACHABLE, "configure_scf_settings(): not called"),
    ("d12_constants.py", "Shift value in Hartree"): (NOT_REACHABLE, "configure_scf_settings(): not called"),
    ("d12_constants.py", "Lock cycles [20]"): (NOT_REACHABLE, "configure_scf_settings(): not called"),
    ("d12_constants.py", "Use SMEAR (Fermi smearing"): (NOT_REACHABLE, "configure_scf_settings(): not called"),
    ("d12_constants.py", "SMEAR value in Hartree"): (NOT_REACHABLE, "configure_scf_settings(): not called"),
    ("d12_constants.py", "Select D3 variant"): (NOT_REACHABLE, "configure_dispersion(): not called"),
    ("d12_constants.py", "Enable Fermi smearing?"): (NOT_REACHABLE, "configure_smearing(): not called"),
    ("d12_constants.py", "Smearing width [0.005]"): (NOT_REACHABLE, "configure_smearing(): not called"),
    # opt2d3 (CRYSTALOptToD3.py): Setup passes -i (one .out), -t and --save-config
    ("CRYSTALOptToD3.py", "Select type (1-10)"): (NOT_REACHABLE, "no -t only (Setup passes it)"),
    ("CRYSTALOptToD3.py", "Use same configuration for all files?"): (NOT_REACHABLE, "a directory of outputs only"),
    ("CRYSTALOptToD3.py", "Save this configuration for future use?"): (NOT_REACHABLE, "--save-config answers it / directory only"),
    ("CRYSTALOptToD3.py", "Enter CRYSTAL output file path"): (NOT_REACHABLE, "no -i only (Setup passes it)"),

    # ---------------------------------------------------------------- reachable, no default: Setup stops
    ("NewCifToD12.py", "Please enter the space group number"): (NO_DEFAULT, "a CIF naming no space group"),
    ("d12_interactive.py", "needs one record"): (NO_DEFAULT, "opt2d12: LSRSH-PBE typed as the replacement functional"),
    ("d12_constants.py", "Basis set directory path"): (NO_DEFAULT, "external basis set 3: Custom path"),
    ("d12_calc_freq.py", "Path: "): (NO_DEFAULT, "FREQ band path 3: Custom labels (Enter is the automatic path)"),
    ("d12_calc_freq.py", "Number of path segments"): (NO_DEFAULT, "FREQ band path 4: Fractional coordinates"),
    ("d12_calc_freq.py", "(3 integers)"): (NO_DEFAULT, "FREQ dispersion supercell 3: transformation matrix rows"),
    ("d12_calc_freq.py", "Tensor values"): (NO_DEFAULT, "FREQ dispersion, polar: the dielectric tensor"),
    ("d12_calc_freq.py", "Select method (1-4): "): (NO_DEFAULT, "FREQ anharmonic method: no default offered"),
    ("d12_calc_freq.py", "H/D atom to displace"): (NO_DEFAULT, "ANHARM's H atom (Enter falls back to atom 1)"),
    ("CRYSTALOptToD3.py", "min (bohr)"): (NO_DEFAULT, "CHARGE/POTENTIAL RANGE for non-periodic directions"),
    ("CRYSTALOptToD3.py", "max (bohr)"): (NO_DEFAULT, "CHARGE/POTENTIAL RANGE for non-periodic directions"),
    ("CRYSTALOptToD3.py", "Point X (x y z)"): (NO_DEFAULT, "ECHG map plane points, POTC custom points"),
    ("d3_interactive.py", "Path: "): (NO_DEFAULT, "BAND path 3: Custom labels (Enter falls back to GAMMA X M GAMMA)"),
    ("d3_interactive.py", "Number of path segments"): (NO_DEFAULT, "BAND path 4: coordinates/mixed segments"),
    ("d3_interactive.py", "Enter atom numbers (e.g., 1 3 5)"): (NO_DEFAULT, "DOSS atom selection 2 (Enter falls back to atom 1)"),
    ("d3_interactive.py", "Enter projection specification"): (NO_DEFAULT, "DOSS manual projections"),
    ("d3_interactive.py", "Enter atom numbers: "): (NO_DEFAULT, "POTC at chosen atoms (Calculate at all atoms? No)"),
    # TRANSPORT's "Minimum/Maximum μ (eV, absolute)" (no trustworthy E_F) are Setup rows with no default
    # (setup.AbsoluteMuField): their rules match them, and unanswered the run stops for both energies

    # ---------------------------------------------------------------- reachable only past a stop
    ("d12_constants.py", "Try again? [Y/n]"): (AFTER_A_STOP, "after the custom basis directory path"),
    ("d12_constants.py", "Use this path anyway?"): (AFTER_A_STOP, "after the custom basis directory path"),
    ("d12_calc_freq.py", "Use fractional coordinates"): (AFTER_A_STOP, "after Number of path segments"),
    ("d12_calc_freq.py", "Enter label pair"): (AFTER_A_STOP, "after Number of path segments"),
    ("d12_calc_freq.py", "Start point (3 values)"): (AFTER_A_STOP, "after Number of path segments"),
    ("d12_calc_freq.py", "End point (3 values)"): (AFTER_A_STOP, "after Number of path segments"),
    ("d12_calc_freq.py", "Number of modes to scan"): (AFTER_A_STOP, "after the anharmonic method"),
    ("d12_calc_freq.py", "Mode number X"): (AFTER_A_STOP, "after the anharmonic method"),
    ("d12_calc_freq.py", "VSCF convergence"): (AFTER_A_STOP, "after the anharmonic method"),
    ("d12_calc_freq.py", "VSCF mixing"): (AFTER_A_STOP, "after the anharmonic method"),
    ("d12_calc_freq.py", "Maximum quanta sum"): (AFTER_A_STOP, "after the anharmonic method"),
    ("d12_calc_freq.py", "Maximum number of modes excited together"): (AFTER_A_STOP, "after the anharmonic method"),
    ("d12_calc_freq.py", "Number of isotopic substitutions"): (AFTER_A_STOP, "after ANHARM's H atom"),
    ("d12_calc_freq.py", "Atom label for substitution"): (AFTER_A_STOP, "after ANHARM's H atom"),
    ("d12_calc_freq.py", "New mass (amu)"): (AFTER_A_STOP, "after ANHARM's H atom"),
    ("d3_interactive.py", "Type (L)abels or (C)oordinates"): (AFTER_A_STOP, "after Number of path segments"),
    ("d3_interactive.py", "Enter two labels"): (AFTER_A_STOP, "after Number of path segments"),
    ("d3_interactive.py", "Six numbers (x1 y1 z1 x2 y2 z2)"): (AFTER_A_STOP, "after Number of path segments"),
    ("d3_interactive.py", "Segment X (e.g., 'G X')"): (AFTER_A_STOP, "after Number of path segments"),
    ("d3_interactive.py", "Shrink factor for k-points [X]"): (AFTER_A_STOP, "after Number of path segments"),
    ("d3_interactive.py", "fractional coordinates (will be scaled by shrink factor)"): (AFTER_A_STOP, "after Number of path segments"),
}

# The questions Setup still answers with Enter on purpose (setup.KNOWN_QUESTIONS), each with its reason and the decision
# 58 coverage row it belongs to (P2-2: GUI Setup leaves TUI-only settings at their default). Every other question the
# CLIs ask on Setup's routes is a form row (setup.FIELDS, setup.CLI_ROWS); tests/test_d58_crystal_map.py checks that
# KNOWN_QUESTIONS holds these patterns and no other.
ENTER_ONLY = {
    "cif2d12": {
        r"Select functional category": ("the Functional row's first menu (the row answers both menus)", "P2-2"),
        r"Select Hartree-Fock category": ("the Functional row's first menu for a Hartree-Fock method", "P2-2"),
        r"Select Hartree-Fock method": ("the Functional row's second menu for a Hartree-Fock method", "P2-2"),
        r"Save these options to .+\? Later --batch runs .+ use them\.": (
            "Setup writes its own settings file", "P2-2"),
        r"Write it in layer group 1 \(every atom\)\?": ("a slab off its layer group's origin: Enter writes layer group 1",
                                                     "P2-2"),
        r"Use original CIF space group.*Select option \(default": ("the CIF's own group, the batch default", "P2-2"),
        r"Use the 'reduced' structure anyway\?": ("no smaller asymmetric unit: the full set either way", "P2-2"),
        r"Match found with tolerance.*Use tolerance \S+\?": ("after a non-default space-group answer", "P2-2"),
        r"Final choice \(default": ("after a non-default space-group answer", "P2-2"),
    },
    "opt2d12": {
        r"Select functional category": ("the Functional row's first menu (the row answers both menus)", "P2-2"),
        r"Select Hartree-Fock category": ("the Functional row's first menu for a Hartree-Fock method", "P2-2"),
        r"Select Hartree-Fock method": ("the Functional row's second menu for a Hartree-Fock method", "P2-2"),
        r"Select basis set type": ("the Basis set row answers it (the type follows from the set)", "P2-2"),
        r"Select (internal|external) basis set": ("the Basis set row answers it", "P2-2"),
        r"Enter another functional, 'm' to choose from the menu, or press Enter to use":
            ("a parent functional MACE cannot identify: Enter uses HSE06, as the CLI says", "P2-2"),
    },
    "opt2d3": {
        r"Select crystal system:": ("BAND's template route: the Band path row and the k-path editor", "P2-2"),
        r"Available templates:.*Select template \(": ("BAND's template route: the Band path row", "P2-2"),
        r"Use mixed label/coordinate segments\?": ("BAND's template route: the k-path editor", "P2-2"),
        r"Segment format:.*Select format \(1-2\)": ("BAND's template route: the k-path editor", "P2-2"),
        r"Number of bands (below|above) Fermi": ("the Bands row's window choice", "P2-2"),
        r"First band \[": ("the Bands row's index choice", "P2-2"),
        r"Last band \[": ("the Bands row's index choice", "P2-2"),
        r"Print eigenvalues to output\?": ("output only: no stored result reads it", "P2-2"),
        r"Atom selection:.*Select \(1-2\)": ("the Projections row's atom choice", "P2-2"),
        r"(Lower|Upper) energy limit \(eV (below|above) Fermi\)": ("the Energy range row", "P2-2"),
        r"Output format:.*Select format \(1-2\)": ("output only: Setup reads DOSS.DAT", "P2-2"),
        r"Print integrated DOS to output\?": ("output only: no stored result reads it", "P2-2"),
        r"Coordinate type \(F\)ractional or \(C\)artesian": ("a 2D charge map's points: per-map geometry", "P2-2"),
        r"Number of points along the B-A segment": ("a 2D charge map's points: per-map geometry", "P2-2"),
        r"Define points:.*Select option \(1-3\)": ("POTC's points: per-run geometry", "P2-2"),
        r"Calculate at all atoms\?": ("POTC's points: per-run geometry", "P2-2"),
        r"Z (minimum|maximum) \(bohr\)": ("POTC's planes: per-run geometry", "P2-2"),
        r"Number of planes \[": ("POTC's planes: per-run geometry", "P2-2"),
        r"Half thickness of the volume": ("POTC's volume: per-run geometry", "P2-2"),
        r"(^|\n)Number of points( in file)?: ": ("POTC's custom points: the points have no default", "P2-2"),
        r"will fail without the wavefunction file.*Continue anyway\?": ("No, the CLI's default; its refusal shows", "P2-2"),
        r"Edit the band k-path \(reorder, reverse, remove or add points\)\?": ("the k-path editor answers it", "P2-2"),
    },
}
