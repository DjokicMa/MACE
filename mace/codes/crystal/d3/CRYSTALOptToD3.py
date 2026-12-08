#!/usr/bin/env python3
"""
CRYSTALOptToD3.py - Generate D3 property input files from CRYSTAL calculations

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group

This script generates CRYSTAL D3 input files for property calculations from completed
CRYSTAL calculations (optimization or single point). It handles:
- BAND: Electronic band structure
- DOSS: Density of states
- TRANSPORT: Boltzmann transport properties  
- CHARGE: Charge density (ECH3/ECHG)
- POTENTIAL: Electrostatic potential (POT3/POTC)
- ORBITALS: Orbitals as Molden files (NEWK + ORBITALS)
- COOP: Bonding populations, COOP and/or COHP between atoms or orbitals (NEWK + COOP/COHP)
- XFAC: X-ray structure factors (XFAC; CRYSTAL's XRD table, XRDSPEC, on request)
- SPOLBP: Spontaneous polarization by the Berry phase (NEWK + POLARI on a reference and on the structure, then SPOLBP)

The script automatically:
- Extracts necessary information from output files
- Copies required binary files (fort.9/fort.98)
- Generates properly formatted D3 input files
- Handles all calculation types interactively
"""

import glob
import os
import shutil
import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any


# Single-sourced full-precision constant.
from mace.constants import HARTREE_TO_EV, ANGSTROM_TO_BOHR

# Import configuration modules
try:
    # Try absolute import first (for package usage)
    from .d3_interactive import (configure_d3_calculation, get_band_info_from_output,
                               parse_basis_set_info, get_atoms_and_shells,
                               generate_orbital_indices, create_doss_projections,
                               extract_shrink_from_d12, extract_shrink_from_out,
                               ghost_atom_labels, GHOST_SUFFIX,
                               orbitals_kchoice, orbitals_file_warnings)
    from .d3_kpoints import (get_band_path_from_symmetry, get_kpoint_coordinates_from_labels,
                           request_static_kpath,
                           extract_and_process_shrink, scale_kpoint_segments, get_seekpath_labels,
                           get_seekpath_full_kpath, get_literature_kpath_vectors, unicode_to_ascii_kpoint,
                           validate_kpoint_labels_for_crystal23, in_plane_path, in_plane_labels,
                           on_chain_path, chain_path_in_zone, CHAIN_PATH_SEGMENTS, CHAIN_PATH_SHRINK, CHAIN_PATH_LABELS,
                           get_crystal_system_from_space_group, CRYSTAL23_VALID_LABELS, own_deck,
                           other_outputs, BARE_WAVEFUNCTION)
except ImportError:
    # Fall back to relative import (for script usage)
    from .d3_interactive import (configure_d3_calculation, get_band_info_from_output,
                               parse_basis_set_info, get_atoms_and_shells,
                               generate_orbital_indices, create_doss_projections,
                               extract_shrink_from_d12, extract_shrink_from_out,
                               ghost_atom_labels, GHOST_SUFFIX,
                               orbitals_kchoice, orbitals_file_warnings)
    from .d3_kpoints import (get_band_path_from_symmetry, get_kpoint_coordinates_from_labels,
                           request_static_kpath,
                           extract_and_process_shrink, scale_kpoint_segments, get_seekpath_labels,
                           get_seekpath_full_kpath, get_literature_kpath_vectors, unicode_to_ascii_kpoint,
                           validate_kpoint_labels_for_crystal23, in_plane_path, in_plane_labels,
                           on_chain_path, chain_path_in_zone, CHAIN_PATH_SEGMENTS, CHAIN_PATH_SHRINK, CHAIN_PATH_LABELS,
                           get_crystal_system_from_space_group, CRYSTAL23_VALID_LABELS, own_deck,
                           other_outputs, BARE_WAVEFUNCTION)
from .d3_config import (save_d3_config, load_d3_config, validate_d3_config,
                      print_d3_config_summary, save_d3_options_prompt,
                      list_available_d3_configs, select_d3_config_file, apply_doss_override, set_doss_override,
                      DOSS_STEP_PRESETS, DOSS_MAX_NPTS,
                      doss_atomic_numbers, doss_span, doss_step_ev, doss_explicit_points,
                      doss_npts, doss_grid_note, doss_window_offer, window_answered, set_non_interactive,
                      non_interactive,
                      DOSS_DEFAULT_WINDOW_EV, doss_window_ha, doss_keeps_all_bands, doss_span_estimate_ev,
                      doss_band_counts, doss_band_index_range, doss_conduction_bands, doss_snap_window,
                      DOSS_BAND_INDEX_SPAN_EV, DOSS_SNAP_MAX_EV, DOSS_REACH_EV,
                      apply_transport_override, set_transport_override, transport_mesh, reciprocal_lengths,
                      TRANSPORT_K_PRESETS)
import sys
from pathlib import Path


from mace.codes.crystal.d12.d12_interactive import yes_no_prompt

# Opt-in "press b to go back" navigation (no-op if menu_nav is unavailable).
try:
    from mace.codes.crystal.d12.menu_nav import run_with_back as _run_with_back
except Exception:  # pragma: no cover - defensive fallback
    def _run_with_back(flow_fn):
        return flow_fn()
from mace.codes.crystal.d12 import menu_nav
from mace.codes.crystal.d12.d12_constants import (SPACEGROUP_SYMBOLS, SPACEGROUP_ALTERNATIVES,
                          SPACEGROUP_SYMBOL_TO_NUMBER)

# Unified MACE visual layer (decision 24: imported plainly; _mace_path found the package).
from mace.utils import ui
from mace.utils import helpfmt


# MAPNET unit keywords (manual 26810-26813): ANGSTROM (the documented default,
# so no keyword is written), BOHR and FRACTION. Only FRACTION and the Angstrom
# default are offered here; anything else is refused rather than guessed at,
# because the two differ by the lattice parameter and CRYSTAL cannot tell that
# a plane was given in the wrong unit.
_MAP_FRACTION_WORDS = {"F", "FRAC", "FRACTION", "FRACTIONAL"}
_MAP_ANGSTROM_WORDS = {"C", "CART", "CARTESIAN", "ANGSTROM"}

# ECH3/POT3 grids of a slab, polymer or molecule (manual p.322 and p.351): SCALE
# multiplies the extent of the atoms along each non-periodic direction, so a flat
# structure (a monolayer along z, a planar chain along z) has none to scale.
# CRYSTAL23 then stops ("GRID3D **** USE RANGE NOT SCALE - SYSTEM HAS ZERO EXTENT
# IN Z", monolayer graphene) or writes a cube one point thick with an infinite
# step (planar polyacetylene). An axis the atoms span less than FLAT_EXTENT_A
# makes the deck use RANGE instead: the atoms' extent plus FLAT_PAD_A on each
# side of every non-periodic direction (Cartesian, written in bohr).
FLAT_EXTENT_A = 0.5
FLAT_PAD_A = 5.0


# Two-component (SOC) parents. The .out markers and the deck's TWOCOMPON block
# are defined once, in mace/utils/calc_detection.py (no copy).
from mace.utils.calc_detection import (is_two_component_deck, is_two_component_output,
                                       orbitals_root)

# The one CRYSTAL dimensionality reader (mace/codes/crystal/dimensionality.py;
# no copy of it exists).
from mace.codes.crystal import dimensionality as _dimensionality

# What properties can do with a two-component (2c-SCF) wavefunction
# (TWO_COMPONENT_D3_TYPES), the properties CRYSTAL computes for periodic
# systems only and the refusal for a molecule: in a module of their own that
# imports nothing heavy, so CRYSTAL's capability record reads them
from mace.codes.crystal.d3_scope import (PERIODIC_ONLY, TWO_COMPONENT_D3_TYPES,  # noqa: E402,F401
                                         molecule_refusal)

# Measured on HPCC (a molecule, stock serial properties on a 2c fort.9):
# ECH3 ends with rc 0 but DENS_CUBE.DAT is 0 bytes. Refused for 0D 2c parents.
TWO_COMPONENT_0D_REFUSED = {"CHARGE", "ECH3", "ECHG"}
TWO_COMPONENT_0D_CUBE_REASON = (
    "Measured on HPCC: the stock properties runs ECH3 on a 2c molecule's fort.9 "
    "with exit code 0 but writes an empty (0-byte) DENS_CUBE.DAT, and ECHG was "
    "never run from one, so MACE writes no charge-density deck for a 0D "
    "two-component parent. Run the charge density from the scalar (1c) SCF.")

_TWO_COMPONENT_REFUSED = {
    "TRANSPORT": "BOLTZTRA", "POTENTIAL": "POT3/POTC/POTM", "POT3": "POT3", "POTC": "POTC",
    "POTM": "POTM", "XFAC": "XFAC", "SPOLBP": "POLARI/SPOLBP",
    "CHARGE+POTENTIAL": "POT3",
}


def _resolve_map_coord_type(value: Any) -> Optional[str]:
    """Map an answer/config value onto "FRACTION" or "ANGSTROM", else None."""
    word = str(value).strip().upper()
    if word in _MAP_FRACTION_WORDS:
        return "FRACTION"
    if word in _MAP_ANGSTROM_WORDS:
        return "ANGSTROM"
    return None


def _strip_run_suffix(stem: str) -> str:
    """The name opt2d3 gives a run's files: its stem without _opt/_sp."""
    for suffix in ['_opt', '_sp', '_OPT', '_SP', '.out', '.log']:
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


# "Edit the band k-path?" is asked at a terminal, or on piped answers with
# --edit-kpath: 1.1.5 did not ask it, so piped 1.1.5 answers keep their order
# (the GUI's Calculation Setup has its own k-path editor).
_EDIT_KPATH = False


def request_kpath_question() -> None:
    """Ask "Edit the band k-path?" on piped answers too (--edit-kpath)."""
    global _EDIT_KPATH
    _EDIT_KPATH = True


def _kpath_question_wanted() -> bool:
    if _EDIT_KPATH:
        return True
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except Exception:
        return False


def slab_2d_path(a: float, b: float, gamma: float) -> Optional[Tuple[List[List[float]], List[str]]]:
    """The high-symmetry path of a slab's own 2D lattice (cell a, b, gamma).

    Fractional coordinates in the slab's reciprocal basis, kz = 0 (manual
    p.310, note 3): square Gamma-X-M-Gamma, rectangular Gamma-X-S-Y-Gamma,
    hexagonal Gamma-M-K-Gamma (K at (1/3, 1/3) for gamma 120, (2/3, 1/3)
    for gamma 60). None for an oblique or centered-rectangular cell.
    """
    same = abs(a - b) <= 1e-4 * max(a, b)
    points = None
    if abs(gamma - 90.0) < 0.01:
        points = ([("GAMMA", (0, 0)), ("X", (0, 0.5)), ("M", (0.5, 0.5)), ("GAMMA", (0, 0))] if same else
                  [("GAMMA", (0, 0)), ("X", (0.5, 0)), ("S", (0.5, 0.5)), ("Y", (0, 0.5)), ("GAMMA", (0, 0))])
    elif same and abs(gamma - 120.0) < 0.01:
        points = [("GAMMA", (0, 0)), ("M", (0.5, 0)), ("K", (1 / 3, 1 / 3)), ("GAMMA", (0, 0))]
    elif same and abs(gamma - 60.0) < 0.01:
        points = [("GAMMA", (0, 0)), ("M", (0.5, 0)), ("K", (2 / 3, 1 / 3)), ("GAMMA", (0, 0))]
    if points is None:
        return None
    segments = [[p[0], p[1], 0, q[0], q[1], 0] for (_, p), (_, q) in zip(points, points[1:])]
    return segments, [name for name, _ in points]


def slab_cell(out_file: str) -> Optional[Tuple[float, float, float]]:
    """a, b, gamma of the slab cell CRYSTAL computed: the last "PRIMITIVE
    CELL" record with its "A B C ALPHA BETA GAMMA" line (the geometry the
    wave function was computed for, or the final optimized one)."""
    try:
        text = Path(out_file).read_text(errors="ignore")
    except OSError:
        return None
    cells = re.findall(r'PRIMITIVE CELL[^\n]*\n\s*A\s+B\s+C\s+ALPHA\s+BETA\s+GAMMA\s*\n'
                       r'\s*([\d.]+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)', text)
    return tuple(float(v) for v in cells[-1]) if cells else None


#: --non-interactive with no wavefunction beside the output (D3Generator._copy_wavefunction)
NO_WAVEFUNCTION = "mace opt2d3: no wavefunction ({name}) beside the output: no deck written"


def run_base(input_file) -> Tuple[str, Optional[Path]]:
    """The name opt2d3 gives the files of an output, and the output beside it that made it keep its whole stem.

    The stem without _opt/_sp. anatase_sp.out and anatase_opt.out side by side would both write anatase_band.d3
    (and anatase_band.f9), the second over the first; so would anatase.out and anatase_sp.out, and anatase_opt_sp.out
    would take the anatase_opt_* name anatase_opt.out keeps when it collides. With another output that has (or makes)
    the same name beside it, each keeps its whole name (and that output is returned, else None)."""
    input_file = Path(input_file).resolve()
    base = _strip_run_suffix(input_file.stem)
    if base != input_file.stem:
        for other in input_file.parent.glob(f"{glob.escape(base)}*"):
            if (other.suffix in ('.out', '.log') and other.resolve() != input_file
                    and base in (other.stem, _strip_run_suffix(other.stem))):
                return input_file.stem, other
    return base, None


class D3Generator:
    """Handle D3 file generation from CRYSTAL output files."""

    def __init__(self, input_file: str, calc_type: str, output_dir: Optional[str] = None,
                 reference: Optional[str] = None, base_name: Optional[str] = None):
        self.input_file = Path(input_file).resolve()
        # SPOLBP: the reference structure's SCF output (--reference; else the settings' reference, else asked)
        self.reference = reference
        self.calc_type = calc_type.upper()
        # the files' name (run_base); base_name: the run name the names of its output folder gave it (_plan_names)
        self.base_name, other = run_base(self.input_file)
        self.file_base = self.base_name      # the name the files beside the output have (the wavefunction's)
        if other is not None:
            ui.info(f"Note: {other.name} is beside {self.input_file.name}; naming the "
                    f"files {self.input_file.stem}_* so neither overwrites the other")
        if base_name is not None:
            self.base_name = base_name
        self.written_deck: Optional[Path] = None      # the deck this run wrote (its folder's record names it)

        self.input_dir = self.input_file.parent
        self.output_dir = Path(output_dir).resolve() if output_dir else self.input_dir
        # the folders as typed, for the paths this run prints (never the resolved form)
        self._typed_dirs = ((self.output_dir, Path(output_dir) if output_dir else Path(input_file).parent),
                            (self.input_dir, Path(input_file).parent))
        
        # Parse output file for structure info
        self.structure_info = self._parse_output_file()
        # True while generate_d3 gathers the settings by asking on stdin
        self._answers_on_stdin = False

    def _can_ask(self) -> bool:
        """May a writer ask a question here?

        At a terminal, or while the settings are being asked on stdin (a
        terminal or answers piped in, as 1.1.1 read them). A run given its
        settings (--config-file, shared settings) with no terminal may not.
        """
        if self._answers_on_stdin:
            return True
        try:
            return sys.stdin is not None and sys.stdin.isatty()
        except Exception:
            return False
    
    def parent_is_two_component(self) -> bool:
        """Whether the parent run was a two-component (TWOCOMPON) SCF: its .out
        has the lines CRYSTAL prints for a 2c-SCF, or its .d12 (same name,
        same folder) has the TWOCOMPON block."""
        try:
            if is_two_component_output(self.input_file.read_text(errors="replace")):
                return True
        except OSError:
            pass
        deck = self.input_file.with_suffix(".d12")
        try:
            return deck.exists() and is_two_component_deck(deck.read_text(errors="replace"))
        except OSError:
            return False

    def _parse_output_file(self) -> Dict[str, Any]:
        """Extract structure information from output file."""
        info = {
            'dimensionality': 3,
            'n_atoms': 0,
            'n_ao': 0,
            'n_electrons': 0,
            'space_group': 1,
            'lattice_type': 'P',
            'crystal_family': 'triclinic',
            'title': self.base_name,
            'atom_elements': []  # List of element symbols for each atom
        }
        
        if not self.input_file.exists():
            ui.warn(f"Warning: Output file not found: {self.shown(self.input_file)}")
            return info
        
        with open(self.input_file, 'r') as f:
            content = f.read()
        
        # Dimensionality: the one CRYSTAL reader (the default 3 when it has no answer)
        dim_read = _dimensionality.from_text(content)[0]
        if dim_read is not None:
            info['dimensionality'] = dim_read
        
        # Number of atoms - use total atoms in unit cell for DOSS projections
        atoms_match = re.search(r'ATOMS IN THE UNIT CELL:\s+(\d+)', content)
        if atoms_match:
            info['n_atoms'] = int(atoms_match.group(1))
        else:
            # Fallback to asymmetric unit if unit cell count not found
            atoms_match = re.search(r'ATOMS IN THE ASYMMETRIC UNIT\s+(\d+)', content)
            if atoms_match:
                info['n_atoms'] = int(atoms_match.group(1))
        
        # Number of AOs
        ao_match = re.search(r'NUMBER OF AO\s+(\d+)', content)
        if ao_match:
            info['n_ao'] = int(ao_match.group(1))
        
        # Number of electrons
        # CRYSTAL prints "N. OF ELECTRONS PER CELL   632" (not PER UNIT CELL)
        elec_match = re.search(r'N\. OF ELECTRONS PER (?:UNIT )?CELL\s+(\d+)', content)
        if elec_match:
            info['n_electrons'] = int(elec_match.group(1))
        
        # Space group symbol and lattice type
        # Updated regex to properly capture full space group symbols like "F D 3 M" or "P -4 M 2"
        # Capture everything after the colon that starts with a letter, then strip whitespace
        sg_symbol_match = re.search(r'SPACE GROUP[^:]*:\s*([A-Z][^$\n]+)', content)
        if sg_symbol_match:
            symbol = sg_symbol_match.group(1).strip()
            # Extract lattice type (first letter)
            if symbol:
                info['lattice_type'] = symbol[0]
                
                # Try to map symbol to space group number
                # First try the symbol as-is
                if symbol in SPACEGROUP_SYMBOL_TO_NUMBER:
                    info['space_group'] = SPACEGROUP_SYMBOL_TO_NUMBER[symbol]
                # Try alternatives mapping (includes spaced versions)
                elif symbol in SPACEGROUP_ALTERNATIVES:
                    info['space_group'] = SPACEGROUP_ALTERNATIVES[symbol]
                # Try removing spaces
                elif symbol.replace(' ', '') in SPACEGROUP_SYMBOL_TO_NUMBER:
                    info['space_group'] = SPACEGROUP_SYMBOL_TO_NUMBER[symbol.replace(' ', '')]
                # Try with dashes
                elif symbol.replace(' ', '-') in SPACEGROUP_SYMBOL_TO_NUMBER:
                    info['space_group'] = SPACEGROUP_SYMBOL_TO_NUMBER[symbol.replace(' ', '-')]
                
        # Space group number - try different patterns
        # Pattern 1: SPACE GROUP NUMBER: 123
        sg_match = re.search(r'SPACE GROUP.*?NUMBER:\s*(\d+)', content)
        if sg_match:
            info['space_group'] = int(sg_match.group(1))

        # A slab names its layer group and the corresponding space group
        # ("TWO-SIDED PLANE GROUP N. 80 : P 6/M M M", "CORRESPONDING SPACE
        # GROUP N. 191"); layer groups are identified by that space group
        # (manual App. A.2, p.421), and the plane-group symbol gives the
        # lattice letter (P or C).
        if info['dimensionality'] == 2:
            sg_match = re.search(r'CORRESPONDING SPACE GROUP N\.\s*(\d+)', content)
            if sg_match:
                info['space_group'] = int(sg_match.group(1))
            lattice_match = re.search(r'PLANE GROUP N\.\s*\d+\s*:\s*([A-Z])', content)
            if lattice_match:
                info['lattice_type'] = lattice_match.group(1)

        # Crystal family
        if 'CRYSTAL FAMILY' in content:
            family_match = re.search(r'CRYSTAL FAMILY\s+:\s+(\w+)', content)
            if family_match:
                info['crystal_family'] = family_match.group(1).lower()
        
        # Title from output
        title_match = re.search(r'^\s*\*+\s+(.+?)\s+\*+', content, re.MULTILINE)
        if title_match:
            info['title'] = title_match.group(1).strip()
        
        # Extract atom elements from ATOM listing
        # Look for pattern like: "1 T 6 C" or "1 T 22 TI" where the trailing token
        # is the element symbol. CRYSTAL prints symbols in ALL CAPS ("TI", "PB",
        # "SI"), so the second letter must also allow uppercase; the old
        # "[A-Z][a-z]?" captured only "T" for titanium and mislabeled every
        # two-letter element in the DOSS atom projections.
        # CRYSTAL reprints the full geometry once per optimization step, so a
        # findall over the whole file multiplied the atom list by the number of
        # steps (e.g. 34 atoms -> 1428 entries for Ti6O11). The leading atom
        # index runs 1..N within one listing and resets on the next block, so
        # collect only the first contiguous, strictly-increasing run. This makes
        # len(atom_elements) == n_atoms again, so the index-bounds checks in the
        # projection code reject out-of-range atoms instead of mislabeling them
        # from a later geometry block. The first n_atoms entries are unchanged,
        # so every valid projection is byte-identical to before.
        atom_pattern = re.compile(r'^\s*(\d+)\s+[TF]\s+\d+\s+([A-Z][A-Za-z]?)\s+', re.MULTILINE)
        atom_elements = []
        last_idx = 0
        for m in atom_pattern.finditer(content):
            idx = int(m.group(1))
            if idx <= last_idx:
                break
            atom_elements.append(m.group(2))
            last_idx = idx
        # GHOSTS atoms keep their basis but are not that element any more;
        # the geometry listing (printed before GHOSTS acts) still names them.
        for label in ghost_atom_labels(content):
            if 0 < label <= len(atom_elements):
                atom_elements[label - 1] += GHOST_SUFFIX
        if atom_elements:
            info['atom_elements'] = atom_elements

        return info
    
    def _copy_wavefunction(self) -> bool:
        """Find the fort.9/fort.98 to copy to the D3 file's name.

        The copy itself is made by _place_wavefunction once the deck is
        written: a run that ends without a deck (input ran out, a path it
        cannot write) used to leave a full <base>_<type>.f9 behind.
        """
        self._pending_wavefunction = None
        # Look for wavefunction files - try various naming patterns
        # The output's own wavefunction first: X_opt_sp.out is named X_opt_*,
        # and X_opt.f9 beside it is the optimization's, not this run's.
        # (by the files' own name, file_base: a run name the output folder gave is not theirs)
        input_stem = self.input_file.stem
        base = self.file_base
        wf_files = [
            f'{input_stem}.f9', f'{input_stem}.f98',
            'fort.9', 'fort.98',
            f'{base}.f9', f'{base}.f98',
        ]

        # Add numbered suffix patterns (sp, sp2, sp3...sp99, opt, opt2...opt99, etc.)
        for suffix in ['sp', 'opt', 'freq', 'soc']:
            # Base suffix without number
            wf_files.extend([
                f'{base}_{suffix}.f9',
                f'{base}_{suffix}.f98'
            ])
            # Numbered suffixes from 2 to 99
            for i in range(2, 100):
                wf_files.extend([
                    f'{base}_{suffix}{i}.f9',
                    f'{base}_{suffix}{i}.f98'
                ])
        
        source_wf = None
        bare, others = None, None     # a bare fort.9/fort.98 beside other outputs: any of theirs (S-67)
        for wf_file in wf_files:
            wf_path = self.input_dir / wf_file
            if wf_path.exists():
                if wf_file in ('fort.9', 'fort.98'):
                    if others is None:
                        others = other_outputs(self.input_file)
                    if others:
                        bare = bare or wf_path
                        continue
                source_wf = wf_path
                break

        if not source_wf:
            if bare is not None:
                ui.info(BARE_WAVEFUNCTION.format(name=bare.name, out=self.input_file.name, n=len(others),
                                                 outputs="output" if len(others) == 1 else "outputs",
                                                 own=f"{input_stem}.f9"))
            if non_interactive():
                # --non-interactive: nothing is asked; main says it in one line (U-350)
                self.missing_wavefunction = f"{input_stem}.f9"
                return False
            print()
            ui.warn("Warning: No wavefunction file (fort.9/fort.98) found!")
            ui.warn("The D3 calculation will fail without the wavefunction file.")
            # Non-interactive (batch/workflow callback): fail cleanly instead of
            # raising EOFError at the prompt. Nothing is on disk yet - the deck
            # is only written after this returns - so just signal failure and
            # let the caller report it instead of claiming success.
            if not self._can_ask():
                ui.err("Aborting D3 file creation (no wavefunction, no terminal to confirm).")
                return False
            cont = yes_no_prompt("Continue anyway?", "no")
            return cont
        
        # Determine target filename based on calculation type
        d3_name = f"{self.base_name}_{self.calc_type.lower()}"
        target_wf = self.output_dir / f"{d3_name}.f9"
        
        if source_wf != target_wf:
            self._pending_wavefunction = (source_wf, target_wf)
        return True

    def _place_wavefunction(self):
        """Copy the wavefunction _copy_wavefunction found, now the deck exists."""
        pending = getattr(self, '_pending_wavefunction', None)
        self._pending_wavefunction = None
        if not pending:
            return
        source_wf, target_wf = pending
        print()
        ui.info(f"Copying wavefunction: {source_wf.name} -> {target_wf.name}")
        shutil.copy2(source_wf, target_wf)
    
    def _parse_manual_projection(self, spec: str, total_shells: Dict, atom_elements: List[str]) -> Optional[str]:
        """Parse manual projection specification and convert to DOSS format.
        
        Handles formats like:
        - "1" or "1C" -> "-1 1  #1C"
        - "C all" or "C" -> element total projection
        - "C S" -> element S orbital projection
        """
        spec = spec.strip()
        if not spec:
            return None
        
        # Check if it's an atom projection (starts with a number)
        if spec[0].isdigit():
            # Extract atom number
            atom_num_match = re.match(r'^(\d+)', spec)
            if atom_num_match:
                atom_num = int(atom_num_match.group(1))
                if 0 < atom_num <= len(atom_elements):
                    element = atom_elements[atom_num - 1]
                    return f"-1 {atom_num}  #{atom_num}{element}"
                else:
                    return None
        
        # Otherwise, it's an element/orbital projection
        parts = spec.split()
        if not parts:
            return None
        
        element = parts[0].upper()
        
        # Check if element exists in the system
        if element not in total_shells:
            return None
        
        # If just element name or "element all", return element total
        if len(parts) == 1 or (len(parts) == 2 and parts[1].lower() == "all"):
            # Create element total projection - combine all orbitals
            all_indices = []
            for shell_type in ["S", "P", "SP", "D", "F"]:
                if shell_type in total_shells[element]:
                    all_indices.extend(total_shells[element][shell_type])
            
            if all_indices:
                return f"{len(all_indices)} {' '.join(map(str, all_indices))}  #{element} all"
            else:
                return None
        
        # Specific orbital type
        if len(parts) == 2:
            orbital_type = parts[1].upper()
            
            # Check if orbital type exists for this element
            if orbital_type in total_shells[element] and total_shells[element][orbital_type]:
                indices = total_shells[element][orbital_type]
                return f"{len(indices)} {' '.join(map(str, indices))}  #{element} {orbital_type}"
            else:
                # Check for combined SP
                if orbital_type == "SP" and "S" in total_shells[element] and "P" in total_shells[element]:
                    # Combine S and P
                    indices = total_shells[element]["S"] + total_shells[element]["P"]
                    return f"{len(indices)} {' '.join(map(str, indices))}  #{element} SP"
                else:
                    return None
        
        return None
    
    def _in_plane_band_config(self, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The BAND settings of a slab, cut to the plane of the slab.

        A slab is periodic in a and b; BAND takes I3 = J3 = 0 in 2D (manual
        p.310, note 3). The path settings were made for the corresponding 3D
        space group, so the segments (or label edges) that leave the kz = 0
        plane are dropped. The title labels are cut the same way, or left out
        when they do not name the segments one to one. When nothing is left,
        the slab's own 2D lattice gives the path; None (no deck) when MACE
        has no path for it.
        """
        config = dict(config)
        space_group = self.structure_info.get('space_group', 1)
        lattice_type = self.structure_info.get('lattice_type', 'P')
        method = config.get("path_method")
        if method == "labels":
            path = config.get("path")
            if not path or path == "auto":
                path = get_band_path_from_symmetry(space_group, lattice_type)
            config["path"] = in_plane_labels(path, space_group, lattice_type)
        elif method != "manual" and config.get("segments"):
            labels = config.get("path_labels")
            if labels is None and config.get("seekpath_full"):
                labels = get_seekpath_labels(space_group, lattice_type, str(self.input_file))
            segments, labels = in_plane_path(config["segments"], labels)
            if not segments:
                # Nothing of this path lies in the plane: take the in-plane
                # SeeK-path path of the corresponding space group.
                frac, _ = get_seekpath_full_kpath(space_group, lattice_type, str(self.input_file))
                frac, _ = in_plane_path(frac)
                labels = get_seekpath_labels(space_group, lattice_type, str(self.input_file))
                note = "using the in-plane SeeK-path path instead"
                if not frac:
                    # Nor does any of that one (a cubic group's X is off the
                    # plane): the path of the slab's own 2D lattice, from the
                    # cell CRYSTAL computed. Never a deck with no segment.
                    cell = slab_cell(str(self.input_file))
                    own = slab_2d_path(*cell) if cell else None
                    if own is None:
                        ui.err("BAND: no segment of this k-path lies in the slab plane, and MACE has no "
                               "2D path for this slab's cell"
                               + (" (a = %.5f, b = %.5f, gamma = %.3f)" % cell if cell else "")
                               + "; no D3 file was written. Give the path as k-point vectors (format 2).")
                        return None
                    frac, labels = own
                    note = f"using the path of the slab's own 2D lattice instead ({'-'.join(labels)})"
                segments, config["shrink"] = scale_kpoint_segments(frac, config.get("shrink", 16))
                ui.warn(f"  No segment of this k-path lies in the slab plane; {note}")
            config["segments"] = segments
            config["in_plane_labels"] = labels
        return config

    def _chain_band_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """The BAND settings of a polymer, cut to its chain axis.

        CRYSTAL23 takes no label records for a polymer (rod groups 1, 28 and
        51 stopped with "BANDE **** FORMAT ERROR IN INPUT DECK") and only the
        k1 component of each point (manual p.310, note 3). A label path, or
        a k-point path with no segment along the chain, becomes Gamma -> X
        whatever space group the polymer's symbol maps to; the along-chain
        segments of a k-point path are kept.
        """
        segments = []
        if config.get("path_method") != "labels" and config.get("segments"):
            segments = chain_path_in_zone(on_chain_path(config["segments"]), config.get("shrink") or 0)
        config = {k: v for k, v in config.items()
                  if k not in ("seekpath_full", "literature_path", "path", "path_labels")}
        config["path_method"] = "coordinates"
        if segments:
            config["segments"] = segments
            config["path_labels"] = ["along the chain"]
        else:
            config.update(segments=[list(s) for s in CHAIN_PATH_SEGMENTS],
                          shrink=CHAIN_PATH_SHRINK, path_labels=list(CHAIN_PATH_LABELS))
        return config

    def _label_path_as_coordinates(self, config: Dict[str, Any],
                                   path: List[str]) -> Optional[Dict[str, Any]]:
        """A label BAND configuration rewritten as opt2d3's k-point vector one.

        The labels' Table 14.1/14.2 coordinates are scaled to integers in
        units of 1/ISS, ISS from the parent's shrink -- the deck opt2d3's
        format 2 writes for the same parent. None when a label has no
        coordinates for this lattice.
        """
        space_group = self.structure_info.get('space_group', 1)
        lattice_type = self.structure_info.get('lattice_type', 'P')
        frac: List[List[float]] = []
        run: List[str] = []
        for label in list(path) + ["|"]:
            if label != "|":
                run.append(label)
                continue
            if len(run) >= 2:
                segments = get_kpoint_coordinates_from_labels(run, space_group, lattice_type)
                if not segments:
                    return None
                frac += segments
            run = []
        if not frac:
            return None
        out_file = str(self.input_file)
        shrink = extract_and_process_shrink(out_file, Path(out_file).stem.split('_')[0],
                                            Path(out_file).parent, {})
        segments, shrink = scale_kpoint_segments(frac, shrink)
        config = dict(config)
        config.update(path_method="coordinates", segments=segments, shrink=shrink,
                      path_labels=list(path))
        return config

    def _write_band_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """Write BAND calculation D3 file (None when no readable deck can be
        written). An edited path (config["band_path"], d3_band_path) is written
        from the deck of the computed path; without one the computed deck is
        returned as it is."""
        deck = self._write_computed_band_d3(config)
        band_path = config.get("band_path")
        if deck is None or not band_path:
            return deck
        from . import d3_band_path as kpath
        parsed = kpath.parse_band_deck(deck)
        try:
            norm = kpath.normalize(band_path)
        except ValueError as exc:
            ui.err(f"BAND: the edited k-path (band_path) cannot be used: {exc}; no D3 file was written.")
            return None
        if parsed and kpath.same_path(norm, parsed["segments"]):
            return deck                     # the computed path as it is: the same deck
        if parsed and parsed["labels_mode"] and not any("k_from" in s or "k_to" in s for s in norm):
            norm = self._crystal_readable_label_edit(norm)
            if norm is None:
                return None
        if parsed and parsed["labels_mode"] and any("k_from" in s or "k_to" in s for s in norm):
            # a point given by coordinates: the whole path is written as coordinates
            converted = self._label_path_as_coordinates(config, kpath.path_tokens(parsed["segments"]))
            if converted is None:
                ui.err("BAND: the edited k-path adds coordinates, but this path's labels have no "
                       "coordinates for this lattice; no D3 file was written.")
                return None
            deck = self._write_computed_band_d3(converted)
            parsed = kpath.parse_band_deck(deck)
        _, warnings = kpath.validate(norm, parsed["segments"] if parsed else None)
        for w in warnings:
            ui.warn(f"  BAND: {w}")
        try:
            edited = kpath.write_band_deck(deck, norm, scale_kpoint_segments,
                                           dimensionality=self.structure_info.get('dimensionality', 3))
        except ValueError as exc:
            ui.err(f"BAND: the edited k-path (band_path) cannot be written: {exc}; no D3 file was written.")
            return None
        ui.info("  BAND: k-path as edited: " + " ".join(kpath.path_tokens(norm)))
        return edited

    def _crystal_readable_label_edit(self, norm: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
        """An edited labels-only path that CRYSTAL23 can read.

        CRYSTAL23 reads BAND labels only from its Tables 14.1/14.2 (manual
        p. 309, note 6); any other label stops the run with "K-POINTS NOT
        CODIFIED". When every label is in the table the path is returned as
        it is. Otherwise every point gets its Table 14.1/14.2 coordinates, so
        the deck is written as coordinates (CRYSTAL does not mix the two
        forms); a label MACE has no coordinates for is refused by name
        (None)."""
        from . import d3_band_path as kpath
        kpts = sys.modules[validate_kpoint_labels_for_crystal23.__module__]
        space_group = self.structure_info.get('space_group', 1)
        lattice_type = self.structure_info.get('lattice_type', 'P')
        system = kpts.get_crystal_system_from_space_group(space_group, lattice_type)
        if system not in kpts.KPOINT_COORDINATES:
            return norm
        valid = kpts.CRYSTAL23_VALID_LABELS.get(system, set())
        shown = kpath.visible(norm)
        labels = list(dict.fromkeys(kpath.canonical_label(s[e]) for s in shown for e in ("from", "to")))
        unread = [lab for lab in labels if lab not in ("GAMMA", "G") and lab not in valid]
        if not unread:
            return norm
        table = kpts.KPOINT_COORDINATES[system]
        missing = [lab for lab in labels if lab not in table]
        if missing:
            ui.err(f"BAND: the edited k-path names {', '.join(unread)}, which CRYSTAL23 does not "
                   f"read as a label for this lattice ({system}, space group {space_group}; "
                   f"manual p. 309, note 6: only the labels of Tables 14.1/14.2, else "
                   f"\"K-POINTS NOT CODIFIED\"), and MACE has no coordinates for "
                   f"{', '.join(missing)} to write the path as coordinates instead. Give the "
                   f"coordinates (k_from/k_to) in band_path. No D3 file was written.")
            return None
        ui.warn(f"  BAND: CRYSTAL23 does not read {', '.join(unread)} as a label for this lattice "
                f"({system}; manual p. 309, note 6), so the edited path is written as "
                f"coordinates (Tables 14.1/14.2).")
        out = []
        for s in norm:
            seg = dict(s)
            for end in ("from", "to"):
                lab = kpath.canonical_label(s[end])
                if lab in table:
                    seg[f"k_{end}"] = list(table[lab])
            out.append(seg)
        return out

    def _offer_band_path_edit(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Ask whether to edit the k-path; the edit goes into config["band_path"]
        (saved with --save-config, as the GUI's Calculation Setup writes it)."""
        from . import d3_band_path as kpath
        try:
            if not yes_no_prompt("\nEdit the band k-path (reorder, reverse, remove or add points)?", "no"):
                return config
        except EOFError:
            return config
        computed = self.computed_band_path(config)
        if not computed:
            ui.warn("  This path cannot be edited here (no BAND segments were computed)")
            return config
        try:
            edited = kpath.edit_interactively(computed, input, print,
                                              self.structure_info.get('dimensionality', 3))
        except EOFError:
            return config
        if edited is None:
            return config
        config = dict(config)
        # points of the computed path by label (so the edit carries over to other
        # materials, as an automatic path does); added points with coordinates
        known = kpath.points(computed)
        config["band_path"] = [{k: v for k, v in seg.items()
                                if not (k.startswith("k_") and kpath.canonical_label(seg[k[2:]]) in known
                                        and kpath._same_k(v, known[kpath.canonical_label(seg[k[2:]])]))}
                               for seg in edited]
        return config

    def computed_band_path(self, config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The segments (labels, fractional k) the deck of ``config`` computes, before any edit."""
        from . import d3_band_path as kpath
        deck = self._write_computed_band_d3({k: v for k, v in config.items() if k != "band_path"})
        parsed = kpath.parse_band_deck(deck) if deck else None
        return parsed["segments"] if parsed else []

    def _write_computed_band_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """The BAND deck of the computed (unedited) path."""
        lines = ["BAND"]

        dimensionality = self.structure_info.get('dimensionality', 3)
        if dimensionality == 1 and config.get("path_method") != "manual":
            config = self._chain_band_config(config)
        if config.get("path_method") == "labels":
            space_group = self.structure_info.get('space_group', 1)
            lattice_type = self.structure_info.get('lattice_type', 'P')
            path = config.get("path")
            if not path or path == "auto":
                path = get_band_path_from_symmetry(space_group, lattice_type)
            # CRYSTAL23 reads BAND labels (ISS = 0) only from its Tables
            # 14.1/14.2 and only in 3D: a triclinic lattice has no table
            # entry ("BANDE **** K-POINTS NOT CODIFIED") and a slab takes no
            # label record at all ("BANDE **** FORMAT ERROR IN INPUT DECK"),
            # both measured with CRYSTAL23. Write the same path as integer
            # coordinates instead, as opt2d3's k-point vector format does.
            if (dimensionality == 2
                    or not validate_kpoint_labels_for_crystal23(path, space_group, lattice_type)[0]):
                converted = self._label_path_as_coordinates(config, path)
                if converted is None:
                    ui.err("BAND: the k-point labels " + " ".join(path) + " cannot be written "
                           "for this lattice (CRYSTAL23 does not recognize them as labels and "
                           "MACE has no coordinates for them); no D3 file was written. Use "
                           "k-point vectors or a manual path instead.")
                    return None
                config = converted

        in_plane = dimensionality == 2
        if in_plane:
            config = self._in_plane_band_config(config)
            if config is None:
                return None

        # Determine the path info for the title
        path_info = ""
        if in_plane and "in_plane_labels" in config:
            labels = config["in_plane_labels"]
            path_info = (" - " + "-".join(l if l == "|" else unicode_to_ascii_kpoint(l) for l in labels)
                         if labels else " - in-plane path")
        elif config.get("path_method") == "labels":
            # Get the path labels
            if "path" in config and config["path"] != "auto":
                path = config["path"]
            else:
                # Auto-detect path
                space_group = self.structure_info.get('space_group', 1)
                lattice_type = self.structure_info.get('lattice_type', 'P')
                path = get_band_path_from_symmetry(space_group, lattice_type)
            # Check if path contains discontinuous segments (indicated by |)
            path_str = []
            for label in path:
                if label == "|":
                    path_str.append("|")
                else:
                    # Convert Unicode to ASCII
                    path_str.append(unicode_to_ascii_kpoint(label))
            path_info = " - " + "-".join(path_str)
        elif config.get("seekpath_full"):
            # Get SeeK-path labels if available
            space_group = self.structure_info.get('space_group', 1)
            lattice_type = self.structure_info.get('lattice_type', 'P')
            seekpath_labels = get_seekpath_labels(space_group, lattice_type, str(self.input_file))
            if len(seekpath_labels) > 1:
                # Join labels with hyphens, preserving | for discontinuities
                path_str = []
                for label in seekpath_labels:
                    if label == "|":
                        path_str.append("|")
                    else:
                        # Convert Unicode to ASCII (though these should already be ASCII)
                        path_str.append(unicode_to_ascii_kpoint(label))
                path_info = " - " + "-".join(path_str)
            else:
                path_info = " - SeeK-path"
        elif config.get("literature_path"):
            # Get literature path labels
            space_group = self.structure_info.get('space_group', 1)
            lattice_type = self.structure_info.get('lattice_type', 'P')
            # Literature paths use the same labels as standard paths for now
            path_labels = get_band_path_from_symmetry(space_group, lattice_type)
            path_str = []
            for label in path_labels:
                if label == "|":
                    path_str.append("|")
                else:
                    path_str.append(unicode_to_ascii_kpoint(label))
            path_info = " - " + "-".join(path_str)
        elif config.get("path_method") == "coordinates":
            # For vector paths, check if we have stored path labels
            if "path_labels" in config:
                path_str = []
                for label in config["path_labels"]:
                    if label == "|":
                        path_str.append("|")
                    else:
                        path_str.append(unicode_to_ascii_kpoint(label))
                path_info = " - " + "-".join(path_str)
            else:
                # Try to get standard path labels
                space_group = self.structure_info.get('space_group', 1)
                lattice_type = self.structure_info.get('lattice_type', 'P')
                path_labels = get_band_path_from_symmetry(space_group, lattice_type)
                path_str = []
                for label in path_labels:
                    if label == "|":
                        path_str.append("|")
                    else:
                        path_str.append(unicode_to_ascii_kpoint(label))
                path_info = " - " + "-".join(path_str)
        elif config.get("path_method") == "manual":
            path_info = " - Manual path"
        
        # Determine the k-path source for the title
        kpath_source = config.get("kpath_source", "default")
        if kpath_source == "seekpath_inv":
            source_info = " - SeeKPath (w.I)"
        elif kpath_source == "seekpath_noinv":
            source_info = " - SeeKPath (no.I)"
        elif kpath_source == "seekpath":
            source_info = " - SeeKPath"
        elif kpath_source == "literature":
            source_info = " - Literature"
        elif kpath_source == "manual":
            source_info = " - Manual"
        elif kpath_source == "template":
            source_info = " - Template"
        elif kpath_source == "fractional":
            source_info = " - Fractional"
        else:
            source_info = " - default"
        
        # Always include material name, source, and path in title
        title = f"{self.base_name} - Band Structure{source_info}{path_info}"
        if config.get("title") and config["title"] != "Band Structure":
            # If there's a custom title, include it
            title = f"{self.base_name} - {config['title']}{source_info}{path_info}"
        lines.append(title)
        
        if config.get("path_method") == "labels":
            # High-symmetry labels - use appropriate path based on space group
            if "path" not in config or config.get("path") == "auto":
                # Auto-detect path based on space group and lattice type
                space_group = self.structure_info.get('space_group', 1)
                lattice_type = self.structure_info.get('lattice_type', 'P')
                path = get_band_path_from_symmetry(space_group, lattice_type)
            else:
                path = config.get("path", ["GAMMA", "X", "M", "GAMMA"])

            # Every label left here is one CRYSTAL23 reads (the others
            # were written as coordinates above)
            validated_path = path

            # Use original label format
            # Count segments exactly as they are emitted below —
            # consecutive pairs within runs between "|" discontinuities.
            # The old counter also paired labels ACROSS each "|", so the
            # NLINE header claimed one more segment than was written and
            # CRYSTAL read END as a segment.
            n_segments = 0
            run_len = 0
            for _label in validated_path:
                if _label == "|":
                    if run_len >= 2:
                        n_segments += run_len - 1
                    run_len = 0
                else:
                    run_len += 1
            if run_len >= 2:
                n_segments += run_len - 1

            shrink = 0
            n_points = config.get("n_points", 1000)

            # Use band range from config
            first_band = config.get("first_band", 1)
            last_band = config.get("last_band")
            if last_band is None:
                last_band = self.structure_info['n_ao'] if self.structure_info['n_ao'] > 0 else 100

            plot = 1 if config.get("plot", True) else 0
            print_eig = 1 if config.get("print_eigenvalues", False) else 0

            lines.append(f"{n_segments} {shrink} {n_points} {first_band} {last_band} {plot} {print_eig}")

            # Add path segments - handle discontinuous paths
            current_segment = []

            def _crystal_label(lbl):
                # CRYSTAL's BAND label records use the single-letter
                # names from its Tables 14.1/14.2 — "GAMMA" is not a
                # recognized label
                return 'G' if lbl.upper() in ('GAMMA', 'Γ') else lbl

            for label in validated_path:
                if label == "|":
                    # End current segment
                    if len(current_segment) >= 2:
                        # Create segments from consecutive points
                        for i in range(len(current_segment) - 1):
                            lines.append(f"{_crystal_label(current_segment[i])} {_crystal_label(current_segment[i+1])}")
                    current_segment = []
                else:
                    current_segment.append(label)

            # Handle final segment
            if len(current_segment) >= 2:
                for i in range(len(current_segment) - 1):
                    lines.append(f"{_crystal_label(current_segment[i])} {_crystal_label(current_segment[i+1])}")
        
        elif config.get("path_method") == "manual":
            # Manual mixed path
            segments = config.get("manual_segments", [])
            n_segments = len(segments)
            shrink = config.get("shrink", 0)
            n_points = config.get("n_points", 1000)
            
            first_band = config.get("first_band", 1) 
            last_band = config.get("last_band")
            if last_band is None:
                last_band = self.structure_info['n_ao'] if self.structure_info['n_ao'] > 0 else 100
            
            plot = 1 if config.get("plot", True) else 0
            print_eig = 1 if config.get("print_eigenvalues", False) else 0
            
            lines.append(f"{n_segments} {shrink} {n_points} {first_band} {last_band} {plot} {print_eig}")
            
            # Add manual segments as-is
            for segment in segments:
                lines.append(segment)
                
        else:
            # Fractional coordinates
            segments = config.get("segments", [])
            n_segments = len(segments)
            shrink = config.get("shrink", 16)
            n_points = config.get("n_points", 1000)
            
            first_band = config.get("first_band", 1) 
            last_band = config.get("last_band")
            if last_band is None:
                last_band = self.structure_info['n_ao'] if self.structure_info['n_ao'] > 0 else 100
            
            plot = 1 if config.get("plot", True) else 0
            print_eig = 1 if config.get("print_eigenvalues", False) else 0
            
            lines.append(f"{n_segments} {shrink} {n_points} {first_band} {last_band} {plot} {print_eig}")
            
            # Add coordinate segments
            for segment in segments:
                lines.append(f"{segment[0]} {segment[1]} {segment[2]}  {segment[3]} {segment[4]} {segment[5]}")
        
        lines.append("END")
        return '\n'.join(lines)
    
    def _newk_mesh(self, d12_file: Path) -> List[str]:
        """The NEWK mesh line(s) for DOSS/TRANSPORT: the parent's SHRINK.

        From the parent .d12 when it is there, else from the mesh its .out
        prints (the same lines), so an .out plus .f9 alone gives the deck the
        .d12 would. Only when neither has a mesh is the dimensionality default
        used, and then it is said.
        """
        dimensionality = self.structure_info.get('dimensionality', 3)
        if d12_file.exists():
            # for_doss=True ensures ISP >= 2*IS
            return [l.strip() for l in extract_shrink_from_d12(
                str(d12_file), for_doss=True, dimensionality=dimensionality)]
        from_out = extract_shrink_from_out(str(self.input_file), for_doss=True,
                                           dimensionality=dimensionality)
        if from_out:
            return [l.strip() for l in from_out]
        is_val = 8 if dimensionality == 3 else 12
        ui.warn(f"Found no .d12 and no SHRINK in {self.input_file.name}; "
                   f"NEWK uses {is_val} {2 * is_val}")
        return [f"{is_val} {2 * is_val}"]

    def _write_doss_d3(self, config: Dict[str, Any]) -> str:
        """Write DOSS calculation D3 file with NEWK and orbital projections."""
        lines = []
        
        # First, we need NEWK
        lines.append("NEWK")
        
        # Extract SHRINK parameters from the output's own D12 file (d3_kpoints.own_deck)
        d12_file = own_deck(self.input_file) or self.input_file.with_suffix('.d12')

        lines.extend(self._newk_mesh(d12_file))
        
        lines.append("1 0")  # IFE=1, IPLO=0
        
        # Now DOSS section
        lines.append("DOSS")
        
        # A saved or example config may carry only "projection_type" (the
        # menu number) without the explicit keys below. Without this, a
        # "1: Total DOS only" config fell through to the per-orbital default.
        # Explicit keys always win.
        proj_type = config.get("projection_type")
        if proj_type in (1, 2, 3, 4) and "project_orbital_types" not in config:
            config = dict(config)
            config["project_orbital_types"] = proj_type != 1
            if proj_type == 2:
                config.setdefault("element_only", True)
            elif proj_type in (3, 4):
                config.setdefault("element_only", False)
                config.setdefault("include_element_totals", proj_type == 3)

        # Determine projection type
        if config.get("manual_projections"):
            # Manual projections (option 6) - handle first
            manual_specs = config.get("manual_projection_specs", [])
            projections = []
            
            # Parse basis set info from output file for validation
            data_list, n_ao = parse_basis_set_info(str(self.input_file))
            total_shells = {}
            
            if data_list:
                # Get atoms and shells
                atoms, atoms_shells = get_atoms_and_shells(data_list)
                # Generate orbital indices
                total_shells = generate_orbital_indices(atoms, atoms_shells)
            
            # Get atom information
            atom_elements = self.structure_info.get('atom_elements', [])
            
            # Parse each manual specification
            for spec in manual_specs:
                parsed_proj = self._parse_manual_projection(spec, total_shells, atom_elements)
                if parsed_proj:
                    projections.append(parsed_proj)
                else:
                    ui.warn(f"Warning: Skipping invalid projection specification: '{spec}'")

            # Update npro to match actual valid projections
            npro = len(projections)
            if npro == 0:
                ui.err("Error: No valid projections found. Using total DOS only.")
                npro = 0
                projections = []
        elif config.get("project_orbital_types", True):
            # Generate orbital projections by element and type (default behavior)
            # Parse basis set info from output file
            data_list, n_ao = parse_basis_set_info(str(self.input_file))
            
            if data_list:
                # Get atoms and shells
                atoms, atoms_shells = get_atoms_and_shells(data_list)
                
                # Generate orbital indices
                total_shells = generate_orbital_indices(atoms, atoms_shells)
                
                # Create projection lines
                element_only = config.get("element_only", False)
                include_totals = config.get("include_element_totals", True)
                projections = create_doss_projections(total_shells, element_only, include_totals)
                npro = len(projections)
                ui.info(f"  Generated {npro} orbital projections")
            else:
                # Fallback when detailed basis set parsing fails
                ui.warn(f"Warning: Could not parse detailed basis set information from {self.input_file}")
                ui.warn("  Cannot create orbital-resolved projections without basis set info")
                ui.warn("  Using total DOS only")
                npro = 0
                projections = []
        elif config.get("project_all_atoms") or config.get("project_atoms"):
            # Manual atom projections
            atom_elements = self.structure_info.get('atom_elements', [])
            if config.get("project_all_atoms"):
                npro = self.structure_info['n_atoms']
                projections = []
                for i in range(npro):
                    if i < len(atom_elements):
                        element = atom_elements[i]
                        projections.append(f"-1 {i+1}  #{i+1}{element}")
                    else:
                        projections.append(f"-1 {i+1}  #Atom{i+1}")
            else:
                atoms = config.get("project_atoms", [])
                npro = len(atoms)
                projections = []
                for a in atoms:
                    atom_idx = a - 1  # atoms are 1-indexed
                    if atom_idx < len(atom_elements):
                        element = atom_elements[atom_idx]
                        projections.append(f"-1 {a}  #{a}{element}")
                    else:
                        projections.append(f"-1 {a}  #Atom{a}")
        else:
            # Total DOS only (option 1)
            npro = 0
            projections = []
        
        # NPT: a number of points as given, else the energy step's (d3_config.doss_npts)
        config = apply_doss_override(config)
        try:
            from .d3_interactive import trusted_fermi_au, band_extents
        except ImportError:
            from .d3_interactive import trusted_fermi_au, band_extents
        try:
            out_text = Path(self.input_file).read_text(errors="replace")
        except OSError:
            out_text = ""

        # Every band at a step that needs more than DOSS_WINDOW_OFFER_NPTS points: the default depends on
        # the periodic dimensionality, on every route (opt2d3's Enter, --non-interactive, a settings file,
        # a workflow step, Setup); all_bands (opt2d3's No, --doss-window all) keeps every band. 3D and 2D:
        # the window around E_F, its bounds moved into band gaps when a BAND run of the SCF gives the bands;
        # 1D: bands by index, since CRYSTAL needs a window's bounds in gaps (d3_config, DOSS_SNAP_MARGIN_EV)
        dim = self.structure_info.get('dimensionality', 3)
        conduction = doss_conduction_bands(config)
        extents = None
        band_index_default = snap_default = False
        if (not config.get("energy_window") and not config.get("band_range") and not doss_keeps_all_bands(config)
                and doss_explicit_points(config) is None):
            span_all = doss_span_estimate_ev(doss_atomic_numbers(out_text))
            step = doss_step_ev(config)
            offer = doss_window_offer(span_all, doss_npts(span_all, None, step), step)
            said = window_answered(offer)       # asked and answered: applied without the sentence again
            counts = doss_band_counts(out_text) if dim == 1 else None
            if dim == 1 and (offer or conduction is not None) and counts is None:
                if not said:
                    ui.warn(f"  Warning: {(offer + '. ') if offer else ''}{self.input_file.name} prints no band "
                            f"counts (NUMBER OF AO, N. OF ELECTRONS and CORE ELECTRONS PER CELL): the deck covers "
                            f"all bands.")
            elif dim == 1 and (offer or conduction is not None):
                first, last = doss_band_index_range(counts, conduction)
                config = {**config, "band_range": (first, last)}
                band_index_default = True
                core, occ = counts["core"], counts["occupied"]
                ecp = f", {counts['semicore']} of them ECP semicore" if counts["semicore"] else ""
                if not said:
                    ui.warn(f"  Warning: {(offer + ': ') if offer else ''}the deck covers bands {first} to {last} "
                            f"instead (a 1D material: by band index, never by energy, since CRYSTAL needs an "
                            f"energy window's bounds in band gaps): above the {core} core bands{ecp}, to "
                            f"{last - occ} bands above the highest occupied one (band {occ}). "
                            f"--doss-conduction-bands N for more conduction bands, --doss-window all for every band")
            elif offer:
                lo, hi = DOSS_DEFAULT_WINDOW_EV
                ef, why = trusted_fermi_au(str(self.input_file))
                if ef is None:
                    if not said:
                        ui.warn(f"  Warning: {offer}. No window around E_F can be written: {why}. The deck "
                                f"covers all bands.")
                else:
                    if not said:
                        ui.warn(f"  Warning: {offer}: the deck covers E_F {lo:g} to +{hi:g} eV instead, without "
                                f"the core levels and the high virtual bands (--doss-window all for every band, "
                                f"--doss-window LO HI for other bounds)")
                    config = {**config, "energy_window": doss_window_ha(lo, hi)}
                    snap_default = True
        if conduction is not None and not band_index_default:
            ui.info(f"  --doss-conduction-bands / conduction_bands applies to a 1D material's bands by index; "
                    f"this {dim}D deck does not use it")

        # A window relative to E_F needs a trustworthy E_F: the SCF's, else a BAND or DOSS run of it
        # (never CRYSTAL's -1.0 placeholder of a spin-locked SCF, nor E = 0); without one, all bands
        fermi = None
        if config.get("energy_window") and not config.get("energy_window_absolute"):
            fermi, why = trusted_fermi_au(str(self.input_file))
            if fermi is None:
                ui.warn(f"  Warning: no energy window around E_F: {why}. The deck covers all bands.")
                config = {k: v for k, v in config.items() if k != "energy_window"}
                snap_default = False

        # The window's bounds in band gaps: the default window's moved outward (never narrowed) by a BAND run
        # of this SCF; a given window is written as given, with a warning on a 1D material
        if config.get("energy_window") and fermi is not None and (snap_default or dim == 1):
            extents = band_extents(str(self.input_file))
            lo_ha, hi_ha = config["energy_window"]
            if extents is None and snap_default:
                ui.info("  No BAND run of this SCF beside it: the window's bounds are not checked against "
                        "the bands")
            elif extents is not None:
                new_lo, new_hi, moved = doss_snap_window(fermi + lo_ha, fermi + hi_ha, extents[2], fermi)
                if moved and snap_default:
                    config = {**config, "energy_window": (new_lo - fermi, new_hi - fermi)}
                    what = ("moved outward into band gaps" if (new_lo, new_hi) != (fermi + lo_ha, fermi + hi_ha)
                            else "are inside bands, with no gap near")
                    ui.warn(f"  The window's bounds {what} (a window bound inside a band stopped CRYSTAL23 on a 1D "
                            f"material): {'; '.join(moved)} (the bands from {extents[0].name})")
                elif moved:
                    inside = "; ".join(m.split(": moved")[0].replace(" was inside", " is inside") for m in moved)
                    ui.warn(f"  Warning: {inside} (the bands from {extents[0].name}): a 1D DOSS with a window "
                            f"bound inside a band stopped CRYSTAL23 (double free or corruption); the default (no "
                            f"--doss-window) takes the bands by index")
                elif snap_default:
                    ui.info(f"  The window's bounds are in band gaps (the bands from {extents[0].name})")
            elif dim == 1:
                ui.warn("  Warning: a 1D DOSS with a window bound inside a band stopped CRYSTAL23 (double free or "
                        "corruption); no BAND run of this SCF is beside it to check the bounds. The default "
                        "(no --doss-window) takes the bands by index")

        # the band-index default's span, for its NPT: the BAND run's bands when it is beside the SCF, else
        # a bound (DOSS_BAND_INDEX_SPAN_EV); the DOS reaches as high as its last band goes
        band_span = None
        if band_index_default:
            band_span = DOSS_BAND_INDEX_SPAN_EV
            extents = band_extents(str(self.input_file))
            first, last = config["band_range"]
            if extents is not None and extents[1] <= first and last - extents[1] < len(extents[2]):
                sel = extents[2][first - extents[1]:last - extents[1] + 1]
                band_span = (max(h for _, h in sel) - min(l for l, _ in sel)) * HARTREE_TO_EV + DOSS_SNAP_MAX_EV
                ef, _ = trusted_fermi_au(str(self.input_file))
                if ef is not None:
                    top = (max(h for _, h in sel) - ef) * HARTREE_TO_EV
                    ui.info(f"  Bands {first} to {last} span {band_span - DOSS_SNAP_MAX_EV:.1f} eV and reach "
                            f"E_F{top:+.1f} eV (the bands from {extents[0].name})")
                    if top < DOSS_REACH_EV:
                        ui.warn(f"  Warning: the DOS will stop at E_F{top:+.1f} eV, below E_F+{DOSS_REACH_EV:g} eV: "
                                f"--doss-conduction-bands N for more conduction bands")

        # Handle band/energy range
        if config.get("energy_window"):
            # Energy window specified - negative band indices trigger BMI/BMA input
            first_band = -1
            last_band = -1
            bmi, bma = config["energy_window"]
            # The configured window is relative to the Fermi level (the prompt collects eV
            # below/above E_F), but CRYSTAL's BMI/BMA record holds ABSOLUTE energies in Hartree
            # (manual, DOSS, p.320: INZB and IFNB negative)
            if fermi is not None:
                bmi += fermi
                bma += fermi
                ui.info(f"  Energy window centered on the Fermi level ({fermi:.6f} Ha"
                        + (f"; {why}" if why else "") + ")")
        elif config.get("band_range"):
            # Specific band range. CRYSTAL stops with "BAND RANGE NOT ALLOWED"
            # for band 0 or a band past the last one (measured on HPCC with
            # the example config's 0 999), so clamp to 1..n_ao when known.
            first_band, last_band = config["band_range"]
            first_band = max(int(first_band), 1)
            n_ao = self.structure_info.get('n_ao', 0)
            if n_ao > 0 and int(last_band) > n_ao:
                last_band = n_ao
            bmi, bma = None, None
        else:
            # All bands (default) - use actual band indices
            first_band = 1
            # Use n_ao as approximation for last band if available
            if self.structure_info.get('n_ao', 0) > 0:
                last_band = self.structure_info['n_ao']
            else:
                last_band = 200  # Safe default
            bmi, bma = None, None

        # the span: an energy window's width, else an estimate from the atoms (the run prints the real one)
        try:
            out_text = Path(self.input_file).read_text(errors="replace")
        except OSError:
            out_text = ""
        span_ev, estimated = ((band_span, True) if band_span else doss_span(config, doss_atomic_numbers(out_text)))
        explicit = doss_explicit_points(config)
        n_points = doss_npts(span_ev, explicit, doss_step_ev(config))
        line, coarse = doss_grid_note(span_ev, n_points, explicit is not None, estimated)
        ui.info(f"  Energy grid: {line}")
        if coarse:
            ui.warn(f"  Warning: {coarse}")

        # IPLO values: 0=no output, 1=fort.25, 2=DOSS.DAT
        # Default to 2 (DOSS.DAT) as it's more commonly used
        output_format = config.get("output_format", 2)
        npol = config.get("npol", 14)  # Default from alldos.py
        
        # nprint: 0=no integrated DOS, 1=print integrated DOS
        if config.get("print_integrated", False):
            nprint = 1
        else:
            nprint = 0
        
        # First line after DOSS
        lines.append(f"{npro} {n_points} {first_band} {last_band} {output_format} {npol} {nprint}")
        
        # Add BMI/BMA if using energy window (only when first_band and last_band are negative)
        if first_band < 0 and last_band < 0 and bmi is not None:
            lines.append(f"{bmi} {bma}")
        
        # Add projection specifications
        for proj in projections:
            lines.append(proj)

        # NPR is a count of printing options, and a nonzero NPR must be
        # followed by that many prtrec pairs (manual, DOSS; App. C: 105 =
        # density of states along energy points). Without the record
        # CRYSTAL read END as it and stopped with "FORMAT ERROR".
        if nprint:
            lines.append("105 -1")

        lines.append("END")
        return '\n'.join(lines)
    
    def _write_transport_d3(self, config: Dict[str, Any]) -> str:
        """Write BOLTZTRA transport calculation D3 file."""
        # CRYSTAL requires the wavefunction to be re-diagonalized first:
        # a bare BOLTZTRA deck aborts with "NEWK MUST BE CALLED BEFORE
        # BOLTZTRA" (real case: phase-5 QA, job 12185576). Same NEWK block
        # the DOSS writer emits.
        lines = ["NEWK"]
        d12_file = own_deck(self.input_file) or self.input_file.with_suffix('.d12')
        # the k mesh: by a spacing along the periodic reciprocal vectors (d3_config.transport_mesh), never
        # coarser than the parent SCF's, whose mesh converges energies, not the transport distribution
        config = apply_transport_override(config)
        parent = self._newk_mesh(d12_file)
        try:
            parent_is = int(parent[0].split()[0])
        except (IndexError, ValueError):
            parent_is = 0
        if parent_is <= 0:
            lines.extend(parent)
        else:
            n, isp, why = transport_mesh(config, parent_is, reciprocal_lengths(str(self.input_file)))
            lines.append(f"{n} {isp}")
            ui.info(f"  TRANSPORT k mesh: NEWK IS {n} ISP {isp} ({why})")
        lines.append("1 0")  # IFE=1 (Fermi recomputed), IPLO=0

        lines.append("BOLTZTRA")
        
        # Temperature range
        t_min, t_max, t_step = config.get("temperature_range", (100, 800, 50))
        lines.append("TRANGE")
        lines.append(f"{t_min} {t_max} {t_step}")
        
        # Chemical potential range
        mu_min, mu_max, mu_step = config.get("mu_range", (-2.0, 2.0, 0.01))
        lines.append("MURANGE")
        lines.append(f"{mu_min} {mu_max} {mu_step}")
        
        # Transport distribution function range
        tdf_min, tdf_max, tdf_step = config.get("tdf_range", (-5.0, 5.0, 0.01))
        lines.append("TDFRANGE")
        lines.append(f"{tdf_min} {tdf_max} {tdf_step}")
        
        # Optional parameters
        tau = config.get("relaxation_time", 10)
        if tau != 10:
            lines.append("RELAXTIM")
            lines.append(str(tau))
        
        smear = config.get("smearing", 0.0)
        if smear > 0:
            lines.append("SMEAR")
            lines.append(str(smear))
            
            smear_type = config.get("smearing_type", 0)
            if smear_type != 0:
                lines.append("SMEARTYP")
                lines.append(str(smear_type))

        # one END closes the BOLTZTRA block, the second terminates the
        # properties deck — with a single END the run computes everything,
        # then aborts with "END OF DATA IN INPUT DECK" while exiting
        lines.append("END")
        lines.append("END")
        return '\n'.join(lines)

    def _cartesian_atoms(self) -> List[Tuple[float, float, float]]:
        """The atoms of the run's last geometry (the one fort.9 holds) as (x, y, z):
        its last "CARTESIAN COORDINATES - PRIMITIVE CELL" table (Angstrom), else its
        last "ATOMS IN THE ASYMMETRIC UNIT" table, whose non-periodic columns are
        Cartesian Angstrom too (the periodic ones are fractional: not used here)."""
        try:
            text = self.input_file.read_text(errors="replace")
        except OSError:
            return []
        num = r"[-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?"
        tables = (("CARTESIAN COORDINATES - PRIMITIVE CELL", rf"^\s*\d+\s+\d+\s+\S+\s+({num})\s+({num})\s+({num})\s*$"),
                  ("ATOMS IN THE ASYMMETRIC UNIT", rf"^\s*\d+\s+[TF]\s+\d+\s+\S+\s+({num})\s+({num})\s+({num})\s*$"))
        for head, pattern in tables:
            start = text.rfind(head)
            if start < 0:
                continue
            row, atoms = re.compile(pattern), []
            for line in text[start:].splitlines()[1:]:
                m = row.match(line)
                if m:
                    atoms.append(tuple(float(x.replace("D", "E").replace("d", "e")) for x in m.groups()))
                elif atoms:
                    break
            if atoms:
                return atoms
        return []

    def _flat_range_records(self, config: Dict[str, Any]) -> Optional[List[str]]:
        """RANGE records (bohr) for ECH3/POT3 when the atoms are flat along a
        non-periodic direction, where SCALE has no extent to scale (see
        FLAT_EXTENT_A); None when SCALE works (or the geometry cannot be read)."""
        dimensionality = self.structure_info['dimensionality']
        axes = {2: [2], 1: [1, 2], 0: [0, 1, 2]}[dimensionality]
        atoms = self._cartesian_atoms()
        if not atoms:
            return None
        lo = [min(a[k] for a in atoms) for k in axes]
        hi = [max(a[k] for a in atoms) for k in axes]
        flat = [k for k, a, b in zip(axes, lo, hi) if b - a < FLAT_EXTENT_A]
        if not flat:
            return None
        pad = float(config.get("range_pad", FLAT_PAD_A))
        ui.info(f"The atoms are flat along {', '.join('XYZ'[k] for k in flat)}: SCALE has no extent to scale "
                f"there, so the grid uses RANGE (the atoms + {pad:g} A on each side).")
        return [" ".join(f"{(a - pad) * ANGSTROM_TO_BOHR:.4f}" for a in lo),
                " ".join(f"{(b + pad) * ANGSTROM_TO_BOHR:.4f}" for b in hi)]

    def _scale_or_flat_range(self, config: Dict[str, Any]) -> List[str]:
        """The non-periodic grid of an ECH3/POT3 deck without use_range: SCALE
        (ZSCALE / YSCALE,ZSCALE / XSCALE,YSCALE,ZSCALE), or RANGE for flat atoms."""
        flat = self._flat_range_records(config)
        if flat is not None:
            return ["RANGE"] + flat
        scale = int(config.get("scale", 3))
        n = {2: 1, 1: 2, 0: 3}[self.structure_info['dimensionality']]
        return ["SCALE", " ".join([str(scale)] * n)]

    def _range_records(self, config: Dict[str, Any]) -> Optional[List[str]]:
        """The two RANGE records for the non-periodic directions (ECH3/POT3).

        Manual 25494-25500 (ECH3, page 322) and 27341-27347 (POT3, page 351):
        RANGE is followed by all the minima on one record and all the maxima on
        the next - ZMIN/ZMAX for a slab, YMIN,ZMIN / YMAX,ZMAX for a polymer,
        XMIN,YMIN,ZMIN / XMAX,YMAX,ZMAX for a molecule - as a "boundary for
        non-periodic dimensions (au)" (manual 25490), i.e. in bohr.

        The values come from the configuration ("range_min"/"range_max") when it
        carries them, otherwise they are prompted for, which needs a terminal.
        Returns None (after reporting) when neither is possible, so the caller
        can abandon the deck instead of writing a truncated one.
        """
        dimensionality = self.structure_info['dimensionality']
        axes = {2: ["Z"], 1: ["Y", "Z"], 0: ["X", "Y", "Z"]}[dimensionality]

        range_min = config.get("range_min")
        range_max = config.get("range_max")
        if range_min is not None or range_max is not None:
            if range_min is None or range_max is None:
                ui.err("RANGE needs both range_min and range_max in the configuration.")
                return None
            if len(range_min) != len(axes) or len(range_max) != len(axes):
                ui.err(f"RANGE for a {dimensionality}D system takes {len(axes)} value(s) "
                       f"({','.join(axes)}) per record, got {len(range_min)} and {len(range_max)}.")
                return None
            return [" ".join(str(v) for v in range_min),
                    " ".join(str(v) for v in range_max)]

        if not self._can_ask():
            # Non-interactive (batch/workflow callback): fail cleanly instead of
            # raising EOFError at the prompt.
            ui.err("RANGE boundaries requested but there is no terminal to ask for them.")
            ui.err('Supply "range_min" and "range_max" (bohr) in the configuration, or use SCALE.')
            return None

        print()
        ui.info("Define explicit ranges for non-periodic directions:")
        mins = [float(input(f"{axis} min (bohr): ")) for axis in axes]
        maxs = [float(input(f"{axis} max (bohr): ")) for axis in axes]
        return [" ".join(str(v) for v in mins), " ".join(str(v) for v in maxs)]

    def _write_charge_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """Write charge density calculation D3 file.

        Returns None (after reporting) when a required piece of input can be
        neither read from the configuration nor prompted for; the caller must
        then write no deck at all.
        """
        lines = []
        
        if config.get("type") == "ECH3":
            lines.append("ECH3")
            lines.append(str(config.get("n_points", 100)))
            
            # Only for non-3D systems do we need SCALE or RANGE
            if self.structure_info['dimensionality'] < 3:
                if config.get("use_range", False):
                    lines.append("RANGE")
                    records = self._range_records(config)
                    if records is None:
                        return None
                    lines.extend(records)
                else:
                    lines.extend(self._scale_or_flat_range(config))
        
        else:  # ECHG
            lines.append("ECHG")
            lines.append(str(config.get("derivative_order", 0)))
            records = self._mapnet_records(config, "ECHG", 324)
            if records is None:
                return None
            lines.extend(records)

        lines.append("END")
        return '\n'.join(lines)

    def _mapnet_records(self, config: Dict[str, Any], keyword: str, page: int) -> Optional[List[str]]:
        """The MAPNET records (manual p. 344) of a 2D map: ECHG (p. 324) and POTM (p. 353) share them.
        None after the refusal when the plane can be neither read nor asked."""
        lines: List[str] = []
        # Need MAPNET input. The records are unconditional for ECHG (manual
        # p. 324 lists "insert MAPNET input records" with no if-clause): a
        # deck of ECHG / IDER / END makes CRYSTAL read END as NPY. So the
        # plane is always asked at a terminal, and a configuration without
        # it (need_map_points false or no map_points) is refused in batch.
        points = config.get("map_points")
        npy = config.get("n_points")

        if points is not None:
            coord_type = _resolve_map_coord_type(config.get("map_coord_type", ""))
            if coord_type is None:
                ui.err('map_points needs an explicit map_coord_type: "F" (FRACTION)')
                ui.err('or "C" (ANGSTROM, the MAPNET default).')
                ui.err("The two differ by the lattice parameter and CRYSTAL cannot")
                ui.err("detect a plane given in the wrong unit.")
                return None
            if len(points) != 3 or any(len(p) != 3 for p in points):
                ui.err(f"MAPNET takes exactly three points A, B, C of three "
                       f"coordinates each; got {len(points)}.")
                return None
            if npy is None:
                npy = 50
                ui.warn(f"No n_points (MAPNET NPY) in the configuration, using {npy}.")
        else:
            if not self._can_ask():
                # Non-interactive (batch/workflow callback): fail cleanly
                # instead of raising EOFError at the prompt.
                ui.err(f"{keyword} needs the MAPNET map plane (manual p. {page}: the MAPNET records "
                       "are mandatory) and there is no terminal to ask; no D3 file was written.")
                ui.err('Supply "map_points" (three points A, B, C) and "map_coord_type" '
                       '("F" or "C") in the configuration (and "n_points", default 50).')
                return None
            print()
            ui.info("Define map plane by three points A, B, C")
            ui.info("Enter coordinates in fractional (crystal) or Cartesian (Angstrom) units")

            answer = input("Coordinate type (F)ractional or (C)artesian [F]: ").strip() or "F"
            # Up to 1.1.5 a "Define charge density map plane? [Y/n]" came
            # first; a piped answer meant for it lands here. Yes asks
            # again, no is the refusal it now is (there is no deck
            # without the plane).
            if answer.lower() in ("y", "yes"):
                answer = input("Coordinate type (F)ractional or (C)artesian [F]: ").strip() or "F"
            elif answer.lower() in ("n", "no"):
                ui.err(f"{keyword} needs the MAPNET map plane (manual p. {page}: the MAPNET records "
                       "are mandatory); no D3 file was written.")
                return None
            coord_type = _resolve_map_coord_type(answer)
            if coord_type is None:
                ui.err(f"'{answer}' is neither FRACTION nor ANGSTROM; not guessing "
                       "the unit of the map plane.")
                return None

            # a point is three numbers; anything else (an answer meant for
            # another question, e.g. a 1.1.5-era stream answering the
            # removed plane question with Enter) is refused, never guessed
            points = []
            for point in ["A", "B", "C"]:
                raw = input(f"Point {point} (x y z): ").strip()
                try:
                    coords = [float(x) for x in raw.split()]
                except ValueError:
                    coords = []
                if len(coords) != 3:
                    ui.err(f"Point {point} is three numbers (x y z), not '{raw}'; no D3 file was written.")
                    return None
                points.append(coords)

            if npy is None:
                raw = input("Number of points along the B-A segment [50]: ").strip()
                try:
                    npy = int(raw or 50)
                except ValueError:
                    ui.err(f"The number of points is a whole number, not '{raw}'; no D3 file was written.")
                    return None

        # MAPNET records: NPY first, then the unit of measure (it
        # applies to subsequent input), then the keyword declaring how
        # the three points are given. "MAPNET" itself is a dummy
        # keyword and is never written into the deck. nBC is chosen by
        # CRYSTAL so the net is as equally spaced as possible.
        # ANGSTROM is the documented default, so it needs no keyword.
        lines.append(str(npy))
        if coord_type == "FRACTION":
            lines.append("FRACTION")
        lines.append("COORDINA")

        # Points
        for i, point in enumerate(points):
            lines.append(f"{point[0]} {point[1]} {point[2]}")

        # End of the MAPNET input block; the deck's own END follows
        lines.append("END")
        return lines

    def _write_potential_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """Write electrostatic potential calculation D3 file.

        Returns None (after reporting) when a required piece of input can be
        neither read from the configuration nor prompted for; the caller must
        then write no deck at all.
        """
        lines = []

        if config.get("type") == "POTM":
            # POTM (manual p. 353): IDER ITOL, then the MAPNET records of the plane (p. 344)
            lines.append("POTM")
            lines.append(f"{config.get('derivative_order', 0)} {config.get('itol', 5)}")
            records = self._mapnet_records(config, "POTM", 353)
            if records is None:
                return None
            lines.extend(records)
        elif config.get("type") == "POT3":
            lines.append("POT3")
            lines.append(str(config.get("n_points", 100)))
            lines.append(str(config.get("itol", 5)))
            
            # Only for non-3D systems do we need SCALE or RANGE
            if self.structure_info['dimensionality'] < 3:
                if config.get("use_range", False):
                    lines.append("RANGE")
                    records = self._range_records(config)
                    if records is None:
                        return None
                    lines.extend(records)
                else:
                    lines.extend(self._scale_or_flat_range(config))
        
        else:  # POTC
            lines.append("POTC")
            ica = config.get("ica", 0)
            
            if ica == 0:  # At points
                if config.get("at_atoms", False):
                    npu = 0
                    ipa = 0 if config.get("all_atoms", True) else 1
                else:
                    npu = config.get("n_points", 0)
                    if config.get("read_file", False):
                        # NPU < 0 is the flag that makes CRYSTAL read the point
                        # coordinates from POTC.INP instead of from the deck
                        npu = -abs(npu)
                    ipa = 0
                
                lines.append(f"{ica} {npu} {ipa}")
                
                # Add custom points if needed. A configuration that carries the
                # coordinates implies custom points: the header has already
                # promised NPU records (manual 27382, "if NPU > 0 insert NPU
                # records"), so if none follow CRYSTAL reads the deck's END as
                # an X,Y,Z triple.
                supplied = config.get("points")
                if (config.get("custom_points", False) or supplied) and npu > 0:
                    if supplied is not None:
                        if len(supplied) != npu:
                            ui.err(f"POTC declares NPU={npu} but {len(supplied)} point(s) "
                                   "were supplied.")
                            ui.err("CRYSTAL reads exactly NPU coordinate records, so the "
                                   "deck would be misread.")
                            return None
                        for point in supplied:
                            lines.append(" ".join(str(v) for v in point))
                    else:
                        if not self._can_ask():
                            # Non-interactive (batch/workflow callback): fail
                            # cleanly instead of raising EOFError at the prompt.
                            ui.err(f"POTC needs {npu} point(s) and there is no terminal to ask.")
                            ui.err('Supply "points" (Cartesian, bohr) in the configuration.')
                            return None
                        print()
                        ui.info("Enter point coordinates (Cartesian, bohr):")
                        for i in range(npu):
                            coords = input(f"Point {i+1} (x y z): ").strip()
                            lines.append(coords)
            
            else:  # Plane/volume averaged
                z_min, z_max = config.get("z_range", (0, 10))
                n_planes = config.get("n_planes", 100)
                
                lines.append(f"{ica} {n_planes} 0")
                lines.append(f"{z_min} {z_max}")
                
                if ica == 3:  # Volume averaged - ZD is read only for ICA=3
                    thickness = config.get("slice_thickness", 0.5)
                    lines.append(str(thickness))
        
        lines.append("END")
        return '\n'.join(lines)
    
    def _parent_d12_text(self) -> Optional[str]:
        """The parent's .d12: the output's own deck (d3_kpoints.own_deck), else None."""
        d12_file = own_deck(self.input_file)
        if d12_file is None:
            return None
        try:
            return d12_file.read_text(errors="replace")
        except OSError:
            return None

    def orbitals_kchoice(self, config: Dict[str, Any]):
        """The NEWK mesh of this output's ORBITALS deck (mace.orbitals.kchoice)."""
        kc = orbitals_kchoice()
        try:
            text = self.input_file.read_text(errors="replace")
        except OSError:
            text = ""
        return kc.choose_kmesh(
            text, config.get("kmesh", "band_edges"),
            dimensionality=self.structure_info.get('dimensionality', 3),
            custom_is=config.get("is"), d12_text=self._parent_d12_text())

    def _write_orbitals_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """Write an ORBITALS deck: the orbitals as Molden files.

        NEWK first (ORBITALS needs it; its mesh is the k points written, no
        mesh line for a molecule), then ORBITALS with the root name
        <deck stem>_orb, ICAR and ILOC each on a line of its own (one line
        "ICAR ILOC" stops properties with FORMAT ERROR IN INPUT DECK, and the
        serial run still exits 0), and one END: ORBITALS has no END of its
        own (measured on CRYSTAL23, HPCC, 0D to 3D).
        """
        why = orbitals_config_refusal(config)
        if why:
            ui.err(why)
            return None
        kc = orbitals_kchoice()
        try:
            choice = self.orbitals_kchoice(config)
        except kc.KChoiceError as e:
            ui.err(f"No ORBITALS deck written: {e}")
            return None
        dimensionality = choice.dimensionality
        ui.info("ORBITALS configuration:")
        if choice.is_ is None:
            ui.info("  Molecule: one Molden file with every molecular orbital")
        else:
            ui.info(f"  k points: {kc.MODE_LABELS.get(choice.mode, choice.mode)}; "
                    f"NEWK IS {choice.is_} ISP {choice.isp}")
            for edge in choice.edges:
                ui.info(f"  {edge.describe()}")
        for note in choice.notes:
            (ui.warn if note.startswith("Warning") else ui.info)(f"  Note: {note}")
        try:
            text = self.input_file.read_text(errors="replace")
        except OSError:
            text = ""
        for warning in orbitals_file_warnings(kc, choice.is_, dimensionality, text):
            ui.warn(f"  Warning: {warning}")

        lines = ["NEWK"]
        lines.extend(choice.newk_lines())
        lines.append("1 0")  # IFE=1 (Fermi level recomputed), NPR=0
        lines.append("ORBITALS")
        lines.append(orbitals_root(f"{self.base_name}_orbitals"))
        lines.append("0" if dimensionality == 0 else "1")  # ICAR (no effect on the files)
        lines.append("0")                                    # ILOC: Bloch orbitals, always
        lines.append("END")
        return '\n'.join(lines)

    def _conventional_lengths(self, cell: str) -> List[float]:
        """The lattice lengths (Angstrom) of the periodic axes of the parent's conventional or primitive cell,
        as the SCF output prints them ("LATTICE PARAMETERS (ANGSTROMS AND DEGREES) - CONVENTIONAL CELL" /
        "- PRIMITIVE CELL": the last of each)."""
        text = Path(self.input_file).read_text(errors="replace")
        tag = "CONVENTIONAL CELL" if cell == "conventional" else "PRIMITIVE CELL"
        found = None
        lines = text.splitlines()
        for i, ln in enumerate(lines[:-2]):
            if "LATTICE PARAMETERS" in ln and ln.rstrip().endswith(tag):
                found = (lines[i + 1].split(), lines[i + 2].split())
        if not found and cell == "conventional":
            # a polymer's output prints no conventional cell: its one periodic axis is the primitive cell's
            return self._conventional_lengths("primitive")
        if not found:
            raise ValueError(f"{self.input_file.name} prints no lattice parameters of the {cell} cell")
        names, vals = found
        dim = self.structure_info.get("dimensionality", 3)
        got = dict(zip(names, (float(v) for v in vals)))
        return [got[k] for k in ("A", "B", "C")[:dim] if k in got]

    def _write_xfac_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """Write an XFAC deck (X-ray structure factors; CRYSTAL23 manual pp. 357-358).

        ``ISS PC``, then ISS records ``H K L`` for a list (ISS > 0), or none for the set CRYSTAL generates
        (ISS < 0: indices below |ISS|). The block is closed by ``END``: the manual's record table names
        A2END, but CRYSTAL23 answers "KEYWORD NOT ALLOWED" to it, and with END it computes the factors
        (measured on HPCC, 2026-11-18, every dimensionality). XRDSPEC (p. 360, ``NRIF LAMBD B``,
        closed by its own END) follows when asked for. The density: the SCF's, or ``PATO 0 0`` first (p. 348).
        """
        from .d3_config import xfac_config_errors, xfac_iss, xfac_wavelength
        problems = xfac_config_errors(config)
        if problems:
            ui.err(f"No XFAC deck written: {'; '.join(problems)}")
            return None
        lam = xfac_wavelength(config.get("wavelength", "CuKa"))
        hi = float(config.get("two_theta_range", [5.0, 90.0])[1])
        cell = config.get("cell", "conventional")
        pc = 1 if cell == "conventional" else 0
        lines: List[str] = []
        if config.get("density", "scf") == "pato":
            lines += ["PATO", "0 0"]
        lines.append("XFAC")
        refl = config.get("reflections", "auto")
        if refl == "auto":
            try:
                iss = xfac_iss(self._conventional_lengths(cell), lam, hi)
            except ValueError as exc:
                ui.err(f"No XFAC deck written: {exc}; give the reflections as a list")
                return None
            lines.append(f"{-iss} {pc}")
        else:
            iss = None
            lines.append(f"{len(refl)} {pc}")
            lines += [" ".join(str(int(x)) for x in r) for r in refl]
        lines.append("END")
        if config.get("xrdspec"):
            nrif = iss if iss is not None else xfac_iss(self._conventional_lengths(cell), lam, hi)
            lines += ["XRDSPEC", f"{nrif} {lam:.6f} {float(config.get('b_iso', 0.0)):g}", "END"]
        lines.append("END")
        return "\n".join(lines)

    def _spolbp_reference(self, config: Dict[str, Any]) -> Optional[Path]:
        """The reference structure's SCF output of a SPOLBP deck (--reference, else the settings' reference)."""
        ref = self.reference or config.get("reference")
        if not ref:
            return None
        ref = Path(ref).expanduser()
        return ref.resolve() if ref.is_absolute() or ref.exists() else (self.input_dir / ref).resolve()

    def _write_spolbp_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """The three decks of the spontaneous polarization (CRYSTAL23 manual sec. 14.18, pp. 361-362).

        ``<base>_spolbp_ref.d3`` and ``<base>_spolbp_pol.d3``: one NEWK (the same mesh for both, IS at least 4,
        IFE 0: comment 4) and POLARI, run with the reference's and the structure's wavefunction (unit 27 kept
        as ``.f27``); ``<base>_spolbp.d3``: SPOLBP, run with the two ``.f27`` files as units 28 (the
        reference's) and 29 and a wavefunction (measured on HPCC: either structure's gives the same output).
        Returns the third deck; the POLARI deck is kept for ``_place_spolbp_decks``. Before writing, the pair
        is checked (comments 1-3, both wavefunctions present): each problem is refused with its two values.
        """
        from mace.codes.crystal.properties import spolbp as SP
        from .d3_config import spolbp_config_errors
        print()         # the last question's answer may have come without a newline (piped answers)
        problems = spolbp_config_errors(config)
        if problems:
            ui.err(f"No SPOLBP deck written: {'; '.join(problems)}")
            return None
        ref = self._spolbp_reference(config)
        if ref is None:
            ui.err(f"No SPOLBP deck written: {SP.NO_REFERENCE}.")
            return None
        if not ref.is_file():
            ui.err(f"No SPOLBP deck written: the reference structure's output {ref} does not exist.")
            return None
        if ref == self.input_file:
            ui.err("No SPOLBP deck written: the reference is the structure's own output; the reference is the "
                   "other structure (λ = 0).")
            return None
        problems = SP.pair_problems(self.input_file, ref)
        ref_wf = SP.wavefunction_of(ref)
        if ref_wf is None:
            problems.append(f"no wavefunction {ref.stem}.f9 beside the reference output {ref.name}: run its SCF and "
                            f"keep its fort.9 as {ref.stem}.f9")
        if problems:
            ui.err(f"No SPOLBP deck written for {self.input_file.name} with the reference {ref.name}:")
            for p in problems:
                ui.err(f"  - {p}")
            return None
        dim = self.structure_info.get("dimensionality", 3)

        def mesh_of(out: Path) -> List[str]:
            d12 = own_deck(out) or out.with_suffix(".d12")
            saved, self.input_file = self.input_file, out
            try:
                return self._newk_mesh(d12)
            finally:
                self.input_file = saved

        newk = SP.newk_records(mesh_of(self.input_file) if dim else [], mesh_of(ref) if dim else [], dim,
                               config.get("newk", "auto"))
        self._spolbp_polari = "\n".join(["NEWK", *newk, "POLARI", "END"])
        self._spolbp_reference_wf = ref_wf
        ui.info(f"  Reference structure (λ = 0): {ref.name}; this structure (λ = 1): {self.input_file.name}")
        ui.info("  NEWK of both POLARI runs: " + " / ".join(newk))
        return "SPOLBP\nEND"

    def _place_spolbp_decks(self, d3_path: Path, reference: Optional[Path] = None) -> None:
        """Write the two POLARI decks beside the SPOLBP deck, each with its wavefunction and its parent record (the
        reference's run ``reference``, the structure's run)."""
        from mace.codes import parent_run
        polari = getattr(self, "_spolbp_polari", None)
        if polari is None:
            return
        structure_wf = d3_path.with_suffix(".f9")
        for part, wf in (("ref", self._spolbp_reference_wf), ("pol", structure_wf)):
            path = d3_path.with_name(f"{d3_path.stem}_{part}.d3")
            path.write_text(polari)
            parent = reference if part == "ref" else self.input_file
            if parent is not None:
                parent_run.write_record(path, parent)
            ui.ok(f"D3 file written: {self.shown(path)} (NEWK + POLARI on the "
                  f"{'reference structure' if part == 'ref' else 'structure'}: unit 27, kept as {path.stem}.f27)")
            if wf is not None and Path(wf).is_file():
                shutil.copy2(wf, path.with_suffix(".f9"))
                ui.info(f"Copying wavefunction: {Path(wf).name} -> {path.stem}.f9")
        ui.info(f"Run {d3_path.stem}_ref.d3 and {d3_path.stem}_pol.d3 first: mace run and mace submit copy their "
                f".f27 files to {d3_path.stem}.f28 and {d3_path.stem}.f29 before {d3_path.name} runs.")

    def _write_coop_d3(self, config: Dict[str, Any]) -> Optional[str]:
        """Write a COOP/COHP deck (bonding populations; CRYSTAL23 manual sec. 14.7, pp. 321-322).

        NEWK as a DOSS deck writes it (the parent's mesh, IFE 1), then a COOP and/or a COHP block with
        the same records: the interactions (d3_coop), the bands by index (the default: above the core
        bands to DOSS's conduction bands) or an energy window around E_F written as BMI, BMA in hartree,
        DOSS's number of points and NPOL, IPLO 1 (fort.25, which the job copies back as <job>.f25).
        None, with the reason printed, when the deck cannot be written.
        """
        from .. import d3_coop
        from .d3_config import coop_config_errors
        from .d3_interactive import band_extents, coop_basis, coop_default_bands, trusted_fermi_au
        problems = coop_config_errors(config)
        if problems:
            ui.err(f"No COOP deck written: {'; '.join(problems)}")
            return None
        basis = coop_basis(str(self.input_file))
        inter = config.get("interactions", "bonds")
        try:
            if isinstance(inter, str) and inter in d3_coop.INTERACTION_MODES:
                interactions = d3_coop.default_interactions(self.input_file, basis, inter)
                if not interactions:
                    ui.err(f"No COOP deck written: no bonded atom pair was found in {self.input_file.name}; "
                           f"give the interactions (atoms 1-2, elements C-H or orbitals 1 s / 2 p)")
                    return None
            else:
                interactions = d3_coop.parse_interactions(inter, basis)
        except d3_coop.InteractionError as exc:
            ui.err(f"No COOP deck written: {exc}")
            return None

        try:
            out_text = Path(self.input_file).read_text(errors="replace")
        except OSError:
            out_text = ""
        n_ao = self.structure_info.get('n_ao', 0)
        window = None
        if config.get("energy_window") or str(config.get("energy_range", "bands")).lower() == "window":
            fermi, why = trusted_fermi_au(str(self.input_file))
            if fermi is None:
                ui.err(f"No COOP deck written: an energy window around E_F needs the Fermi energy ({why}); "
                       f"take the bands by index instead")
                return None
            lo, hi = config.get("energy_window") or doss_window_ha(*DOSS_DEFAULT_WINDOW_EV)
            window = (fermi + float(lo), fermi + float(hi))
            extents = band_extents(str(self.input_file))
            if extents is not None:
                inside = [f"{w * HARTREE_TO_EV:.3f} eV" for w in window
                          if any(b_lo <= w <= b_hi for b_lo, b_hi in extents[2])]
                if inside:
                    ui.err(f"No COOP deck written: the window bound(s) {', '.join(inside)} fall inside a band "
                           f"(the bands from {extents[0].name}); {d3_coop.WINDOW_PAGE}")
                    return None
            else:
                ui.warn(f"  No BAND run of this SCF beside it: the window's bounds are not checked against the "
                        f"bands ({d3_coop.WINDOW_PAGE})")
            first = last = -1
            span_ev = (window[1] - window[0]) * HARTREE_TO_EV
        else:
            if config.get("band_range"):
                first, last = (int(b) for b in config["band_range"])
            else:
                default = coop_default_bands(str(self.input_file), config)
                if default is None:
                    ui.warn(f"  {self.input_file.name} prints no band counts: the deck covers all bands")
                    default = (1, n_ao or 200)
                first, last = default
            if n_ao > 0 and last > n_ao:
                last = n_ao
            span_ev = DOSS_BAND_INDEX_SPAN_EV
            extents = band_extents(str(self.input_file))
            if extents is not None and extents[1] <= first and last - extents[1] < len(extents[2]):
                sel = extents[2][first - extents[1]:last - extents[1] + 1]
                span_ev = (max(h for _, h in sel) - min(l for l, _ in sel)) * HARTREE_TO_EV + DOSS_SNAP_MAX_EV
        npts = config.get("n_points", "auto")
        npt = int(npts) if npts != "auto" else doss_npts(span_ev, None, doss_step_ev(config))
        npol = int(config.get("npol", d3_coop.NPOL_DEFAULT))

        print()
        ui.info("COOP/COHP configuration:")
        ui.info(f"  {len(interactions)} interaction(s): {', '.join(i.label for i in interactions)}")
        ui.info("  Energy range: " + (f"bands {first} to {last}" if window is None else
                                       f"{window[0]:.6f} to {window[1]:.6f} Ha (BMI, BMA)"))
        ui.info(f"  {npt} energy points, NPOL {npol}")

        lines = ["NEWK"]
        d12_file = own_deck(self.input_file) or self.input_file.with_suffix('.d12')
        lines.extend(self._newk_mesh(d12_file))
        lines.append("1 0")  # IFE=1 (the Fermi level of the new net), NPR=0
        for keyword in d3_coop.QUANTITY_KEYWORDS[str(config.get("quantity", "both")).lower()]:
            lines.extend(d3_coop.block(keyword, interactions, npt, first, last, npol, window))
        lines.append("END")
        return '\n'.join(lines)

    def generate_d3(self, shared_config: Optional[Dict[str, Any]] = None,
                    answers_on_stdin: Optional[bool] = None) -> Optional[Dict[str, Any]]:
        """Generate the D3 file based on calculation type.
        
        Returns:
            Configuration dictionary if successful, None otherwise
        """
        # With no settings given they are asked on stdin, and so are the
        # writers' own questions; answers piped in that run out end the
        # run with no deck instead of an EOFError traceback. Settings shared
        # by a multi-file run were themselves answered on stdin, so each
        # file's own questions are too (answers_on_stdin=True).
        self._answers_on_stdin = (not shared_config if answers_on_stdin is None
                                  else answers_on_stdin)
        try:
            return self._generate_d3(shared_config)
        except EOFError:
            menu_nav.input_ended()
        except RuntimeError as e:
            # A 3D SeeK-path path without seekpath (d3_kpoints.SeekpathRequired,
            # matched by name: the module can be imported under two names), or
            # more than one deck beside the output is its own (SeveralDecks)
            if type(e).__name__ == "SeveralDecks":
                print()
                print(f"mace opt2d3: {e}", file=sys.stderr)
                return None
            if type(e).__name__ != "SeekpathRequired":
                raise
            print()
            ui.err(str(e))
            return None
        finally:
            self._answers_on_stdin = False

    def shown(self, path) -> str:
        """``path`` relative to the working folder when it lies inside it, else under its folder as the user
        typed it (the input's, or --output-dir), else as it is: never the resolved form of a typed path."""
        path = Path(path)
        try:
            return str(path.relative_to(Path.cwd()))
        except ValueError:
            pass
        for real, typed in self._typed_dirs:
            try:
                return str(typed / path.relative_to(real))
            except ValueError:
                continue
        return str(path)

    def _generate_d3(self, shared_config: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        print()
        ui.rule(f"Generating {self.calc_type} D3 file")
        ui.info(f"Input file: {self.shown(self.input_file)}")
        ui.info(f"Base name: {self.base_name}")

        # A molecule first: BAND/DOSS/TRANSPORT need a periodic structure,
        # whatever else the parent is (so no 2c "supported" line precedes it).
        dimensionality = self.structure_info.get('dimensionality', 3)
        why = molecule_refusal(self.calc_type, dimensionality)
        if why:
            ui.err(why)
            return None

        # A two-component (SOC) parent: only what manual sec. 6.4 supports.
        if self.parent_is_two_component():
            if self.calc_type == "ORBITALS":
                # mace.orbitals.kchoice.SOC_REFUSAL: CRYSTAL23 crashes on it
                ui.err(f"Not writing an ORBITALS deck: {self.input_file.name} is a two-component "
                       f"run. {orbitals_kchoice().SOC_REFUSAL}")
                return None
            if self.calc_type not in TWO_COMPONENT_D3_TYPES:
                record = _TWO_COMPONENT_REFUSED.get(self.calc_type, self.calc_type)
                ui.err(f"Not writing a {self.calc_type} deck: {self.input_file.name} is a "
                       f"two-component (SOC) run, and {record} is not among the properties "
                       f"CRYSTAL23 supports from a 2c-SCF (manual sec. 6.4, p. 183: NEWK, "
                       f"BAND, ECHG, ECH3, PPAN, PROPS2COMP, ANBD, BWIDTH, DOSS, TOPO).")
                return None
            if dimensionality == 0 and self.calc_type in TWO_COMPONENT_0D_REFUSED:
                ui.err(f"Not writing a {self.calc_type} deck: {self.input_file.name} is a "
                       f"two-component (SOC) molecule. {TWO_COMPONENT_0D_CUBE_REASON}")
                return None
            ui.info(f"The parent is a two-component (SOC) run; {self.calc_type} is among "
                    f"the properties the manual supports from it (sec. 6.4, p. 183).")
            # Measured on HPCC with the stock serial properties on a 2c fort.9.
            if self.calc_type == "BAND":
                ui.info("Measured: the stock properties runs BAND on a 2c fort.9 and writes "
                        "all 2 x NAO spinor bands to BAND.DAT (manual p. 166); a deck "
                        "asking for bands 1-NAO gave all 2 x NAO.")
            elif self.calc_type == "DOSS":
                ui.warn("Note: the stock properties runs DOSS on a 2c fort.9 once the DOSS "
                        "record is valid (measured). A 2c run has 2 x NAO spinor bands "
                        "(manual p. 166); which of them a band range MACE takes from NAO "
                        "selects was not measured, so check the band range in the deck.")
            elif self.calc_type == "CHARGE":
                ui.info("Measured: the stock properties runs ECH3 on a periodic 2c fort.9 "
                        "(DENS_CUBE.DAT written); ECHG was not run from one.")

        # Check if wavefunction exists and copy it
        # ALL calculation types need the wavefunction file
        if not self._copy_wavefunction():
            return None
        
        def transport_fermi_or_refuse():
            """(E_F in Hartree, why) for a TRANSPORT deck whose μ range is relative to E_F, or (None, why)
            after the refusal: both routes (a settings file, one output's answers) give one text."""
            try:
                from .d3_interactive import trusted_fermi_au
            except ImportError:
                from .d3_interactive import trusted_fermi_au
            fermi_au, why = trusted_fermi_au(str(self.input_file))
            if fermi_au is None:
                ui.err(f"  Error: no TRANSPORT deck for {self.input_file.name}: its chemical potentials are "
                       f"relative to E_F, and there is {why[0].lower() + why[1:] if why else 'none'}. "
                       f"Give an absolute range (mu_reference \"absolute\", mu_range in eV) or run BAND or "
                       f"DOSS from this SCF first.")
            return fermi_au, why

        # Configure calculation - use shared config if provided
        if shared_config:
            config = shared_config.copy()  # Make a copy to allow modifications
            
            # For BAND calculations with automatic path, recalculate path for each material
            if self.calc_type == "BAND" and config.get("auto_path", False):
                # Re-extract space group for this specific material
                space_group = self.structure_info.get('space_group', 1)
                lattice_type = self.structure_info.get('lattice_type', 'P')
                # The default path (Enter, the workflow's default) is SeeK-path for a
                # 3D crystal only; a slab or polymer takes the label path
                # (d3_kpoints.default_band_format). A chosen format 4 is kept.
                if (config.get("kpath_default") and config.get("seekpath_full")
                        and self.structure_info.get('dimensionality', 3) in (1, 2)):
                    from .d3_kpoints import default_label_band_config
                    config = default_label_band_config(config)
                    ui.info("  A slab or polymer: the default band path is the high-symmetry label path")
                
                if config.get("path_method") == "labels":
                    # Get appropriate band path for THIS material's symmetry
                    from .d3_kpoints import get_band_path_from_symmetry
                    config["path"] = get_band_path_from_symmetry(space_group, lattice_type)
                    config["kpath_source"] = "default"  # Label-based paths use default source
                    ui.info(f"  Using band path for space group {space_group}: {' → '.join(config['path'])}")
                elif config.get("path_method") == "coordinates":
                    # Convert labels to coordinates for THIS material's symmetry
                    from .d3_kpoints import (get_band_path_from_symmetry, get_kpoint_coordinates_from_labels,
                                           get_seekpath_full_kpath, get_literature_kpath_vectors)
                    
                    if config.get("seekpath_full", False):
                        # Use SeeK-path full path
                        result = get_seekpath_full_kpath(space_group, lattice_type, str(self.input_file))
                        if result:
                            frac_segments, kpath_info = result

                            # For seekpath library results, use the library's calculated shrink factor
                            # This ensures exact integer representation of parametric k-points
                            if kpath_info.get('source') in ('seekpath_library', 'seekpath_data_parametric') and 'shrink_factor' in kpath_info:
                                shrink = kpath_info['shrink_factor']
                                ui.info(f"    Using seekpath library's shrink factor: {shrink}")
                            else:
                                # Fall back to D12's shrink factor
                                shrink = extract_and_process_shrink(str(self.input_file), self.base_name,
                                                                   self.input_dir, config)

                            # Scale fractional coordinates
                            coord_segments, adjusted_shrink = scale_kpoint_segments(frac_segments, shrink)
                            config["segments"] = coord_segments
                            config["shrink"] = adjusted_shrink
                            # Store SeeK-path labels
                            config["path_labels"] = get_seekpath_labels(space_group, lattice_type, str(self.input_file))
                            # Store k-path source info
                            if kpath_info.get("source") == "literature":
                                config["kpath_source"] = "literature"
                            elif kpath_info.get("source") == "default":
                                config["kpath_source"] = "default"
                            elif kpath_info.get("has_inversion"):
                                config["kpath_source"] = "seekpath_inv"
                            else:
                                config["kpath_source"] = "seekpath_noinv"
                            ui.info(f"  Using SeeK-path full k-path for space group {space_group} with shrink={adjusted_shrink}")
                        else:
                            # Fallback - try literature path first
                            frac_segments = get_literature_kpath_vectors(space_group, lattice_type)
                            if frac_segments:
                                # Use literature path
                                shrink = extract_and_process_shrink(str(self.input_file), self.base_name,
                                                                   self.input_dir, config)
                                coord_segments, adjusted_shrink = scale_kpoint_segments(frac_segments, shrink)
                                config["segments"] = coord_segments
                                config["shrink"] = adjusted_shrink
                                config["path_labels"] = get_band_path_from_symmetry(space_group, lattice_type)
                                config["kpath_source"] = "literature"
                                ui.info(f"  SeeK-path not available, using literature k-path for space group {space_group}")
                            else:
                                # Final fallback to standard path
                                path_labels = get_band_path_from_symmetry(space_group, lattice_type)
                                frac_segments = get_kpoint_coordinates_from_labels(path_labels, space_group, lattice_type)
                                # Segment extremes are expressed in units of 1/ISS, so the
                                # fractional vectors must be scaled by the shrink factor
                                shrink = extract_and_process_shrink(str(self.input_file), self.base_name,
                                                                   self.input_dir, config)
                                coord_segments, adjusted_shrink = scale_kpoint_segments(frac_segments, shrink)
                                config["segments"] = coord_segments
                                config["shrink"] = adjusted_shrink
                                config["path_labels"] = path_labels  # Store labels for title
                                config["kpath_source"] = "default"
                                ui.info(f"  SeeK-path not available, using standard k-point vectors for space group {space_group}")
                    
                    elif config.get("literature_path", False):
                        # Use literature path ("default" when there is none)
                        frac_segments = get_literature_kpath_vectors(space_group, lattice_type)
                        config["kpath_source"] = "literature" if frac_segments else "default"
                        if frac_segments:
                            # Extract and process shrink factor
                            shrink = extract_and_process_shrink(str(self.input_file), self.base_name, 
                                                               self.input_dir, config)
                            
                            # Scale fractional coordinates
                            coord_segments, adjusted_shrink = scale_kpoint_segments(frac_segments, shrink)
                            config["segments"] = coord_segments
                            config["shrink"] = adjusted_shrink
                            # Store path labels (literature paths use standard labels for now)
                            config["path_labels"] = get_band_path_from_symmetry(space_group, lattice_type)
                            ui.info(f"  Using literature k-path for space group {space_group} with shrink={adjusted_shrink}")
                        else:
                            # Fallback
                            path_labels = get_band_path_from_symmetry(space_group, lattice_type)
                            frac_segments = get_kpoint_coordinates_from_labels(path_labels, space_group, lattice_type)
                            # Segment extremes are expressed in units of 1/ISS, so the
                            # fractional vectors must be scaled by the shrink factor
                            shrink = extract_and_process_shrink(str(self.input_file), self.base_name,
                                                               self.input_dir, config)
                            coord_segments, adjusted_shrink = scale_kpoint_segments(frac_segments, shrink)
                            config["segments"] = coord_segments
                            config["shrink"] = adjusted_shrink
                            config["path_labels"] = path_labels  # Store labels for title
                            ui.info(f"  Literature path not available, using standard k-point vectors for space group {space_group}")
                    
                    else:
                        # Standard path - need to scale coordinates
                        config["kpath_source"] = "default"
                        path_labels = get_band_path_from_symmetry(space_group, lattice_type)
                        frac_segments = get_kpoint_coordinates_from_labels(path_labels, space_group, lattice_type)
                        
                        # Extract and process shrink factor
                        shrink = extract_and_process_shrink(str(self.input_file), self.base_name, 
                                                           self.input_dir, config)
                        
                        # Scale fractional coordinates by shrink factor
                        coord_segments, adjusted_shrink = scale_kpoint_segments(frac_segments, shrink)

                        config["segments"] = coord_segments
                        config["path_labels"] = path_labels  # Store labels for title
                        config["shrink"] = adjusted_shrink
                        ui.info(f"  Using k-point vectors for space group {space_group} with shrink={adjusted_shrink}")

            # For BAND calculations with bands around Fermi, recalculate for each material
            if self.calc_type == "BAND" and config.get("bands") == "fermi":
                # Extract band info for this material
                try:
                    from .d3_interactive import get_band_info_from_output
                except ImportError:
                    from .d3_interactive import get_band_info_from_output
                band_info = get_band_info_from_output(str(self.input_file))

                if band_info.get('valence_bands', 0) > 0:
                    # Get offsets from config
                    bands_below = config.get("bands_below_fermi", 500)
                    bands_above = config.get("bands_above_fermi", 600)

                    # Calculate actual band numbers for THIS material
                    first = max(1, band_info['valence_bands'] - bands_below)
                    last = min(band_info['n_bands'], band_info['valence_bands'] + bands_above)

                    config["first_band"] = first
                    config["last_band"] = last
                    ui.info(f"  Material has {band_info['valence_bands']} valence bands (Fermi level)")
                    ui.info(f"  Selected bands {first} to {last} ({bands_below} below + {bands_above} above Fermi)")
                else:
                    # Fallback to all bands
                    ui.warn("  Warning: Could not determine Fermi level, using all bands")
                    config["first_band"] = 1
                    config["last_band"] = None

            # TRANSPORT with μ relative to E_F (the default; "vbm": the top of the occupied bands, which
            # is the E_F an insulator's sources give): MURANGE holds absolute eV, so it needs a
            # trustworthy E_F for this material, never CRYSTAL's -1.0 placeholder or E = 0
            if self.calc_type == "TRANSPORT" and config.get("mu_reference") in ("fermi", "vbm"):
                fermi_au, why = transport_fermi_or_refuse()
                if fermi_au is None:
                    return None
                fermi_energy_ev = fermi_au * HARTREE_TO_EV
                if config.get("mu_range_type") == "auto_fermi" or "mu_relative_range" not in config:
                    # a saved (cleaned) configuration holds the range relative to E_F
                    mu_min_rel, mu_max_rel, mu_step = config.get("mu_range", (-2.0, 2.0, 0.01))
                else:
                    mu_min_rel, mu_max_rel = config["mu_relative_range"]
                    mu_step = config.get("mu_range", (0, 0, 0.01))[2]
                mu_min_abs = fermi_energy_ev + mu_min_rel
                mu_max_abs = fermi_energy_ev + mu_max_rel
                config["mu_range"] = (mu_min_abs, mu_max_abs, mu_step)
                # TDFRANGE is absolute eV too (the TDF.DAT's energies): the transport distribution must
                # cover the chemical potentials, so its range is relative to E_F as theirs is
                if "tdf_relative_range" in config:
                    tdf_lo, tdf_hi = config["tdf_relative_range"]
                    tdf_step = config.get("tdf_range", (0, 0, 0.01))[2]
                else:
                    tdf_lo, tdf_hi, tdf_step = config.get("tdf_range", (-5.0, 5.0, 0.01))
                config["tdf_range"] = (fermi_energy_ev + tdf_lo, fermi_energy_ev + tdf_hi, tdf_step)
                ui.info(f"  Using Fermi energy {fermi_energy_ev:.3f} eV" + (f" ({why})" if why else ""))
                ui.info(f"  Chemical potential range: {mu_min_abs:.3f} to {mu_max_abs:.3f} eV; transport "
                        f"distribution {config['tdf_range'][0]:.3f} to {config['tdf_range'][1]:.3f} eV")
        else:
            config = configure_d3_calculation(self.calc_type, str(self.input_file), reference=self.reference)
            # μ left relative to E_F with no E_F to place it (--non-interactive asks no absolute energies):
            # refused as on the settings-file route; answers given with an E_F set mu_relative_range
            if (self.calc_type == "TRANSPORT" and config and config.get("mu_reference") in ("fermi", "vbm")
                    and "mu_relative_range" not in config):
                if transport_fermi_or_refuse()[0] is None:
                    return None
        
        # Generate D3 content
        if self.calc_type == "BAND":
            if not shared_config and self._can_ask() and not config.get("band_path") and _kpath_question_wanted():
                config = self._offer_band_path_edit(config)
            d3_content = self._write_band_d3(config)
            if d3_content is None:
                return None
        elif self.calc_type == "DOSS":
            d3_content = self._write_doss_d3(config)
        elif self.calc_type == "TRANSPORT":
            d3_content = self._write_transport_d3(config)
        elif self.calc_type == "ORBITALS":
            d3_content = self._write_orbitals_d3(config)
        elif self.calc_type == "COOP":
            d3_content = self._write_coop_d3(config)
        elif self.calc_type == "XFAC":
            d3_content = self._write_xfac_d3(config)
        elif self.calc_type == "SPOLBP":
            d3_content = self._write_spolbp_d3(config)
        elif self.calc_type in ["CHARGE", "ECH3", "ECHG"]:
            d3_content = self._write_charge_d3(config)
        elif self.calc_type in ["POTENTIAL", "POT3", "POTC"]:
            d3_content = self._write_potential_d3(config)
        elif self.calc_type == "CHARGE+POTENTIAL":
            # Combined ECH3+POT3 calculation
            # The config already contains charge_config and potential_config from configure_d3_calculation
            if "charge_config" in config and "potential_config" in config:
                # Using config (either from shared_config or just configured)
                charge_config = config["charge_config"]
                potential_config = config["potential_config"]
            else:
                # This shouldn't happen if configure_d3_calculation worked correctly
                ui.err("Error: CHARGE+POTENTIAL configuration missing charge_config or potential_config")
                return None
            
            # Write combined file - drop the charge block's terminating END so
            # the combined deck carries exactly one. This must be a SUFFIX
            # strip: rstrip('\nEND') strips the character SET {\n,E,N,D} and
            # would eat into a data line ending in any of those characters.
            charge_block = self._write_charge_d3(charge_config)
            if charge_block is None:
                return None
            potential_block = self._write_potential_d3(potential_config)
            if potential_block is None:
                return None
            if charge_block.endswith("\nEND"):
                charge_block = charge_block[:-len("\nEND")]
            d3_content = charge_block
            d3_content += "\n" + potential_block

        else:
            ui.err(f"Error: Unknown calculation type {self.calc_type}")
            return False

        # A writer returns None when it could not obtain a required record
        # (map plane, POTC points, RANGE boundaries). Write nothing at all: a
        # truncated deck is worse than a missing one, because the caller checks
        # for the file.
        if d3_content is None:
            if self.calc_type != "SPOLBP":          # SPOLBP's writer said why
                ui.err("No D3 file written (incomplete configuration).")
            return None

        # The difference density (Density 2, PATO): a second deck, the charge block after PATO 0 0
        pato_deck = None
        if self.calc_type in ("CHARGE", "ECH3", "ECHG", "CHARGE+POTENTIAL"):
            charge_cfg = config.get("charge_config", {}) if self.calc_type == "CHARGE+POTENTIAL" else config
            if str(charge_cfg.get("density", "total")).lower() == "pato":
                if self.parent_is_two_component():
                    ui.err(f"Not writing the difference density: {self.input_file.name} is a two-component (SOC) "
                           f"run, and PATO is not among the properties CRYSTAL23 supports from a 2c-SCF (manual "
                           f"sec. 6.4, p. 183: NEWK, BAND, ECHG, ECH3, PPAN, PROPS2COMP, ANBD, BWIDTH, DOSS, TOPO). "
                           f"No D3 file was written.")
                    return None
                charge_text = d3_content if self.calc_type != "CHARGE+POTENTIAL" else charge_block + "\nEND"
                pato_deck = pato_charge_deck(charge_text)

        # Write D3 file: <base>_<type>.d3; an XFAC deck of the superposition of atomic densities (PATO) is
        # <base>_xfac_pato.d3, so it never replaces the SCF density's <base>_xfac.d3 (F456-188, as <base>_charge_pato)
        stem = self.calc_type.lower()
        if self.calc_type == "XFAC" and str(config.get("density", "scf")).lower() == "pato":
            stem = "xfac_pato"
            pending = getattr(self, '_pending_wavefunction', None)
            if pending:
                self._pending_wavefunction = (pending[0], pending[1].with_name(f"{self.base_name}_{stem}.f9"))
        d3_filename = f"{self.base_name}_{stem}.d3"
        d3_path = self.output_dir / d3_filename
        # a piped answer refused on the way here: no deck (Rule B, round 259)
        menu_nav.stop_if_answers_refused()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(d3_path, 'w') as f:
            f.write(d3_content)
        # the deck's parent run, beside it as <deck stem>.handoff/handoff.json: the database records that parent
        from mace.codes import parent_run
        parent_run.write_record(d3_path, self.input_file)
        
        print()
        ui.ok(f"D3 file written: {self.shown(d3_path)}")
        menu_nav.note_written(d3_path)
        self.written_deck = d3_path
        self._place_wavefunction()
        if self.calc_type == "SPOLBP":
            self._place_spolbp_decks(d3_path, reference=self._spolbp_reference(config))
        if pato_deck is not None:
            pato_path = self.output_dir / f"{self.base_name}_charge_pato.d3"
            pato_path.write_text(pato_deck)
            parent_run.write_record(pato_path, self.input_file)
            ui.ok(f"D3 file written: {self.shown(pato_path)} (the superposition of atomic densities, PATO: its grid "
                  f"minus the first deck's is the difference density)")
            wf = d3_path.with_suffix(".f9")
            if wf.is_file():
                shutil.copy2(wf, pato_path.with_suffix(".f9"))

        # Additional instructions
        print()
        ui.info("To run the calculation:")
        ui.info(f"1. Make sure the wavefunction file is present: {self.base_name}_{stem}.f9")
        ui.info(f"2. Submit the job with the D3 file: {d3_filename}")

        if self.calc_type == "BAND":
            print()
            ui.info("Output files:")
            ui.info("  - BAND.DAT: Band structure data")
            ui.info("  - fort.25: Band structure for plotting")
        elif self.calc_type == "DOSS":
            print()
            ui.info("Output files:")
            ui.info("  - DOSS.DAT: Density of states data")
            ui.info("  - fort.25: DOS for plotting (if requested)")
        elif self.calc_type == "TRANSPORT":
            print()
            ui.info("Output files:")
            ui.info("  - SIGMA.DAT: Electrical conductivity")
            ui.info("  - SEEBECK.DAT: Seebeck coefficient")
            ui.info("  - SIGMAS.DAT: σS product")
            ui.info("  - KAPPA.DAT: Thermal conductivity")
            ui.info("  - TDF.DAT: Transport distribution function")
        elif self.calc_type == "ORBITALS":
            root = orbitals_root(f"{self.base_name}_orbitals")
            print()
            ui.info("Output files:")
            if self.structure_info.get('dimensionality', 3) == 0:
                ui.info(f"  - {root}.molden: every molecular orbital")
            else:
                ui.info(f"  - {root}_<k>_K<ijk>_real.molden (and _complex.molden): "
                        f"every band at each k point")
        elif self.calc_type == "COOP":
            print()
            ui.info("Output files:")
            ui.info("  - fort.25 (copied back as <job>.f25): the COOP/COHP curve of each interaction and the "
                    "total DOS, per spin")
        
        # Return the configuration for potential saving
        return config


def pato_charge_deck(charge_text: str) -> str:
    """The difference density's deck: PATO with IBN 0 (the crystal's basis set) and NPR 0 (CRYSTAL23 manual,
    PATO, p. 348), then the same ECH3 or ECHG block. A second deck, as one deck's second ECH3 overwrites
    the first one's DENS_CUBE.DAT (measured on HPCC with CRYSTAL23)."""
    return "PATO\n0 0\n" + charge_text


def orbitals_config_refusal(config: Dict[str, Any]) -> Optional[str]:
    """Why an ORBITALS configuration cannot be written, or None.

    ILOC 1 (Wannier functions from LOCALWF) is refused: those files are not
    usable (the coefficients are normalized neither as home-cell nor as
    Γ-folded functions, measured on Si and polyyne), and Pproperties aborts on
    it. Wannier functions go through the Wannier90 / lcao2wannier route.
    """
    iloc = config.get("iloc", config.get("ILOC", 0))
    if str(iloc).strip() not in ("0", "", "None", "False") or config.get("wannier"):
        kc = orbitals_kchoice()
        return (f"ORBITALS with ILOC {iloc} is not written: {kc.WANNIER_ROUTE}. "
                f"MACE writes ILOC 0 (Bloch orbitals) only.")
    return None


def _shown_input(path) -> str:
    """An input as the user gave it, or relative to the working folder when a folder scan found it there."""
    path = Path(path)
    if path.is_absolute():
        try:
            return str(path.relative_to(Path.cwd()))
        except ValueError:
            return str(path)
    return str(path)


def _plan_names(inputs, calc_type: str, args) -> Dict[str, Any]:
    """The names of the decks ``inputs`` write: {resolved input: base, "_record": the folder whose record is kept}.

    With an output folder that is not an input's own (``-o``), the base each output's files take there is settled
    for all of them before the first deck (``CrystalOutToCif.folder_names``, keyed by the base ``run_base`` gives,
    with the folder's record): two outputs of one base are named apart, the table of names is printed when that
    happened, and one line names a deck another output wrote. ``--name FILE=NAME`` sets a base. ``--dry-run`` prints
    the deck each output would write and ends here. A name that cannot be used ends the command (exit 2)."""
    from mace.core import names
    from mace.codes.crystal.d12.CrystalOutToCif import folder_names
    stem = calc_type.lower()
    shown = [_shown_input(p) for p in inputs]
    out_dir = args.output_dir
    planned: Dict[str, Any] = {}
    try:
        given = names.parse_names(args.name or [], shown)
        apart = [p for p in shown if out_dir is not None and Path(p).resolve().parent != Path(out_dir).resolve()]
        if apart:
            mine = {str(Path(p).resolve()) for p in apart}
            plan, notes = folder_names(str(Path(out_dir).resolve()), out_dir, apart, lambda p: run_base(p)[0],
                                       lambda run: f"{run}_{stem}.d3",
                                       explicit={r: n for r, n in given.items() if r in mine})
            if plan.acted:
                print()
                for line in names.table(plan):
                    print(line)
            for line in notes:
                print(line)
            planned["_record"] = (out_dir, mine)
            for row in plan.rows:
                planned[str(Path(row.path).resolve())] = row.run_name
        rest = [p for p in shown if p not in apart]
        if rest and given:
            plan = names.plan(rest, key=lambda p: run_base(p)[0],
                              explicit={r: n for r, n in given.items() if r in {str(Path(p).resolve()) for p in rest}})
            for row in plan.rows:
                if row.why == names.WHY_USER:
                    planned[str(Path(row.path).resolve())] = row.run_name
    except ValueError as exc:
        ui.err(f"mace opt2d3: {exc}")
        sys.exit(2)
    if getattr(args, "dry_run", False):
        print()
        for p in shown:
            base = planned.get(str(Path(p).resolve())) or run_base(p)[0]
            folder = out_dir if out_dir is not None else str(Path(p).parent)
            print(f"Would write: {os.path.join(folder, f'{base}_{stem}.d3')}")
        sys.exit(0)
    return planned


def _record_deck(generator, planned: Dict[str, Any], said: set) -> None:
    """Name the deck ``generator`` wrote in the record of the output folder ``_plan_names`` planned (nothing in a
    folder MACE stages for itself); a record that cannot be kept is one note, said once."""
    from mace.core import names
    deck = getattr(generator, "written_deck", None)
    folder, inputs = planned.get("_record", (None, ()))
    if deck is None or folder is None or str(generator.input_file) not in inputs:
        return
    note = names.record.write(folder, {deck.name: str(generator.input_file)})
    if note and note not in said:
        said.add(note)
        print(note)


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        formatter_class=helpfmt.MaceHelpFormatter,
        description="""\
Generate CRYSTAL D3 property calculation input files.

The CRYSTAL output is given with --input/-i (or every .out in the current
directory with --batch). There is no positional argument.""",
        epilog="""\
Examples:
  %(prog)s --input optimized.out --calc-type BAND   # band structure
  %(prog)s -i optimized.out -t DOSS               # density of states
  %(prog)s -i optimized.out -t TRANSPORT          # transport (BOLTZTRA)
  %(prog)s -i optimized.out -t CHARGE             # charge density map
  %(prog)s -i optimized.out -t POTENTIAL          # potential map
  %(prog)s -i optimized.out -t CHARGE+POTENTIAL   # both maps
  %(prog)s -i optimized.out -t ORBITALS           # Molden orbitals
  %(prog)s -i optimized.out -t COOP               # COOP/COHP bonding
  %(prog)s -i optimized.out -t XFAC               # X-ray diffraction
  %(prog)s -i polar.out -t SPOLBP --reference reference.out
  %(prog)s --batch --calc-type BAND               # every .out here""",
    )
    
    parser.add_argument(
        "--input", "-i",
        metavar="FILE",
        help="CRYSTAL output file (.out or .log)"
    )
    parser.add_argument(
        "--calc-type", "-t", "--calc_type",
        dest="calc_type",
        metavar="TYPE",
        choices=[
            "BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP"],
        help="Type of property calculation: BAND, DOSS, TRANSPORT, CHARGE, POTENTIAL, "
             "CHARGE+POTENTIAL, ORBITALS, COOP, XFAC or SPOLBP"
    )
    parser.add_argument(
        "--batch", "-b",
        action="store_true",
        help="Process all .out files in current directory"
    )
    parser.add_argument(
        "--shared-settings", "-s",
        action="store_true",
        help="Use shared settings for all files in batch mode"
    )
    parser.add_argument(
        "--config-file", "-c",
        metavar="FILE",
        help="Load D3 configuration from JSON file"
    )
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="Save configuration to JSON file after interactive setup"
    )
    parser.add_argument(
        "--options-file",
        type=str,
        default=None,
        metavar="FILE",
        help="Filename for saving configuration (suppresses interactive prompt)"
    )
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="List available D3 configuration files"
    )
    parser.add_argument(
        "--output-dir", "-o",
        metavar="DIR",
        help="Output directory for generated D3 files (default: same as input file)"
    )
    parser.add_argument(
        "--static-kpath",
        action="store_true",
        help="Write the static HPKOT table path for a 3D SeeK-path BAND path when "
             "seekpath is not installed (SeeK-path's standard cell, which can differ "
             "from CRYSTAL's); without it such a deck stops. Same as MACE_STATIC_KPATH=1"
    )
    parser.add_argument(
        "--edit-kpath",
        action="store_true",
        help="BAND: ask \"Edit the band k-path?\" when the answers are piped in too "
             "(it is asked only at a terminal otherwise)"
    )
    parser.add_argument(
        "--density-question",
        action="store_true",
        help="CHARGE, CHARGE+POTENTIAL: ask \"Density\" (the SCF density, or its difference from the "
             "superposition of atomic densities, PATO, written as a second deck <name>_charge_pato.d3) when the "
             "answers are piped in too (it is asked only at a terminal otherwise; a settings file's "
             "density key sets it)"
    )
    parser.add_argument(
        "--doss-step",
        metavar="STEP|PRESET",
        help="DOSS: the energy step of the DOS grid in eV, or screening (0.2), standard (0.02, the "
             "default) or fine (0.005); the deck gets ceil(span / step) points, 1000-20000"
    )
    parser.add_argument(
        "--doss-points",
        type=int,
        metavar="N",
        help="DOSS: this many energy points, as given (e.g. 1000 to screen many structures)"
    )
    parser.add_argument(
        "--doss-window",
        nargs="+",
        metavar="LO HI|all",
        help="DOSS: the energies from LO to HI eV around E_F (e.g. -20 15, the default of a 3D or 2D material "
             "when every band would need more than 5000 points, its bounds moved outward into band gaps when a "
             "BAND run of the SCF is beside it; needs a trustworthy E_F: the SCF's, else a BAND or DOSS run of "
             "it), or all: every band. A 1D material's default takes the bands by index instead"
    )
    parser.add_argument(
        "--doss-conduction-bands",
        type=int,
        metavar="N",
        help="DOSS: a 1D material's bands by index (its default) run to N bands above the highest occupied "
             "one (default: as many as the valence bands, at least the minimal valence shells' bands and 4)"
    )
    parser.add_argument(
        "--transport-k",
        metavar="SPACING|PRESET",
        help="TRANSPORT: the k-point spacing of BOLTZTRA's NEWK mesh in 1/Å (2*pi included), or screening (the "
             "parent SCF's mesh), standard (the default) or fine; never coarser than the parent's mesh"
    )
    parser.add_argument(
        "--transport-is",
        type=int,
        metavar="IS",
        help="TRANSPORT: this NEWK shrinking factor, as given (ISP = 2 IS)"
    )
    parser.add_argument(
        "--reference",
        metavar="FILE",
        help="SPOLBP: the reference structure's SCF output (λ = 0: the same cell, the atoms in their "
             "reference positions, the same settings; its .f9 beside it)"
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Answer every question with its default (Enter)"
    )
    parser.add_argument(
        "--name", action="append", default=[], metavar="FILE=NAME",
        help="Name the decks of the output FILE NAME_<type>.d3 (repeat for more outputs; default: none)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show the deck each output would write, and write nothing"
    )

    from mace.utils.folder_settings import both_spellings      # --out-file or --out_file (round 70 Q9 a)
    args = both_spellings(parser).parse_args()
    menu_nav.set_command("mace opt2d3")
    if args.doss_step is not None and args.doss_points is not None:
        parser.error("give --doss-step or --doss-points, not both")
    if args.doss_points is not None and not 2 <= args.doss_points <= DOSS_MAX_NPTS:
        parser.error(f"--doss-points takes 2 to {DOSS_MAX_NPTS} points (DOSS.DAT's header prints NPT + 2 "
                     "in five digits)")
    if args.doss_step is not None:
        try:
            if str(args.doss_step).strip().lower() not in DOSS_STEP_PRESETS and float(args.doss_step) <= 0:
                raise ValueError
        except ValueError:
            parser.error(f"--doss-step takes a step in eV larger than 0 or one of {', '.join(DOSS_STEP_PRESETS)}")
    if args.doss_window is not None:
        if [w.lower() for w in args.doss_window] == ["all"]:
            args.doss_window = ["all"]
        else:
            try:
                args.doss_window = [float(w) for w in args.doss_window]
            except ValueError:
                args.doss_window = None
            if not args.doss_window or len(args.doss_window) != 2 or not args.doss_window[0] < 0 < args.doss_window[1]:
                parser.error("--doss-window takes LO < 0 < HI, in eV around E_F (e.g. -20 15), or all")
    if args.doss_conduction_bands is not None and args.doss_conduction_bands < 1:
        parser.error("--doss-conduction-bands takes a number of bands, at least 1")
    set_doss_override(args.doss_step, args.doss_points, args.doss_window, args.doss_conduction_bands)
    if args.transport_k is not None and args.transport_is is not None:
        parser.error("give --transport-k or --transport-is, not both")
    if args.transport_is is not None and args.transport_is < 1:
        parser.error("--transport-is takes a shrinking factor of at least 1")
    if args.transport_k is not None:
        try:
            if str(args.transport_k).strip().lower() not in TRANSPORT_K_PRESETS and float(args.transport_k) <= 0:
                raise ValueError
        except ValueError:
            parser.error(f"--transport-k takes a spacing in 1/Å larger than 0 or one of "
                         f"{', '.join(TRANSPORT_K_PRESETS)}")
    set_transport_override(args.transport_k, args.transport_is)
    if args.non_interactive:
        set_non_interactive(True)
        # every question gets the empty answer (its default); a question without one stops the run
        import io
        sys.stdin = io.StringIO("\n" * 500)
    if args.static_kpath:
        request_static_kpath()
    if args.edit_kpath:
        request_kpath_question()
    if args.density_question:
        from .d3_interactive import request_density_question
        request_density_question()
    
    # Handle --list-configs
    if args.list_configs:
        configs = list_available_d3_configs()
        if configs:
            print()
            ui.info("Available D3 configuration files:")
            for config in configs:
                ui.info(f"  - {config}")
        else:
            print()
            ui.info("No D3 configuration files found in current directory.")
        return
    
    # If no input file and not batch mode, check if there are .out files in current dir
    found_said = False      # the "Found N output files" line, said once
    if not args.input and not args.batch:
        out_files = list(Path.cwd().glob("*.out"))
        if out_files:
            # Automatically switch to batch mode if .out files found
            args.batch = True
            found_said = True
            print()
            ui.info(f"Found {len(out_files)} output {'file' if len(out_files) == 1 else 'files'} "
                    f"in the current folder:")
            for f in sorted(out_files)[:5]:  # Show first 5
                ui.info(f"  - {f.name}")
            if len(out_files) > 5:
                ui.info(f"  ... and {len(out_files) - 5} more")
    
    if args.batch:
        # Batch mode
        if hasattr(args, 'batch_dir') and args.batch_dir:
            # Use the directory specified by the user
            out_files = list(args.batch_dir.glob("*.out"))
            batch_dir = args.batch_dir
        else:
            # Use current working directory
            out_files = list(Path.cwd().glob("*.out"))
            batch_dir = Path.cwd()
            
        if not out_files:
            ui.info(f"No .out files found in {batch_dir}")
            return

        if not found_said:
            ui.info(f"Found {len(out_files)} output {'file' if len(out_files) == 1 else 'files'}")

        # A config file's calculation_type answers the type question: load it
        # first (it was loaded after the question, so a batch run with nothing
        # on stdin hit the menu and the config's type was never used).
        loaded_config = load_d3_config(args.config_file) if args.config_file else None
        config_calc_type = (loaded_config or {}).get("calculation_type")

        # Get calculation type
        if not args.calc_type and not config_calc_type:
            print()
            print("Select calculation type for all files:")
            print("1: BAND - Electronic band structure")
            print("2: DOSS - Density of states")
            print("3: TRANSPORT - Transport properties")
            print("4: CHARGE - Charge density")
            print("5: POTENTIAL - Electrostatic potential")
            print("6: CHARGE+POTENTIAL - Combined calculation")
            print("7: ORBITALS - Orbitals as Molden files")
            print("8: COOP - Bonding populations (COOP/COHP)")
            print("9: XFAC - X-ray structure factors and diffraction")
            print("10: SPOLBP - Spontaneous polarization (Berry phase)")

            calc_types = {
                "1": "BAND", "2": "DOSS", "3": "TRANSPORT",
                "4": "CHARGE", "5": "POTENTIAL", "6": "CHARGE+POTENTIAL",
                "7": "ORBITALS", "8": "COOP", "9": "XFAC", "10": "SPOLBP"
            }
            try:
                choice = input("\nSelect type (1-10): ").strip()
                while choice not in calc_types:
                    # Re-prompt instead of silently defaulting a typo to BAND, which
                    # would generate the wrong property calculation with no warning
                    # (same contract as the single-file path).
                    menu_nav.note_refused()
                    ui.warn(f"  '{choice}' is not a valid choice; enter a number 1-10.")
                    choice = input("Select type (1-10): ").strip()
            except EOFError:
                ui.print("Without questions: give --calc-type, or a config file with calculation_type.")
                menu_nav.input_ended()
            calc_type = calc_types[choice]
        else:
            calc_type = args.calc_type or config_calc_type
        planned = _plan_names(out_files, calc_type, args)
        said = set()

        # Ask about shared settings if not specified and more than one file
        # (a config file is shared by every file already)
        if not args.shared_settings and len(out_files) > 1 and not args.config_file:
            print()
            ui.info("Multiple files detected. Use shared settings for all files?")
            use_shared = yes_no_prompt("Use same configuration for all files?", "yes")
            args.shared_settings = use_shared
        
        # Configure shared settings if requested
        shared_config = None
        
        # Load from config file if specified
        if args.config_file:
            shared_config = loaded_config
            if shared_config:
                print_d3_config_summary(shared_config)
                # Validate configuration
                is_valid, errors = validate_d3_config(shared_config)
                if not is_valid:
                    ui.err("Configuration validation errors:")
                    for error in errors:
                        ui.err(f"  - {error}")
                    # exit non-zero: callers (workflow engine) detect failure
                    # by exit code / missing output, not by parsing stderr
                    sys.exit(1)
                # Override calc_type from config if present
                if "calculation_type" in shared_config:
                    calc_type = shared_config["calculation_type"]
            else:
                ui.err(f"Failed to load configuration from {args.config_file}")
                sys.exit(1)
        elif args.shared_settings:
            print()
            ui.rule("Configuring shared settings for all files")
            # Use first file as reference for getting structure info
            first_file = str(out_files[0])
            # Shared-settings config is gathered BEFORE any per-file mkdir/copy, so it is
            # safe to run under the back controller ("press b to go back"). Per-file mode
            # (generate_d3) is left unwrapped: its writers' questions come after
            # _copy_wavefunction's checks, which must not be replayed.
            try:
                shared_config = _run_with_back(lambda: configure_d3_calculation(calc_type, first_file))
            except RuntimeError as e:
                if type(e).__name__ == "SeveralDecks":
                    print()
                    print(f"mace opt2d3: {e}", file=sys.stderr)
                    sys.exit(1)
                if type(e).__name__ != "SeekpathRequired":
                    raise
                print()
                ui.err(str(e))
                sys.exit(1)
            print()
            ui.ok("Shared settings configured")

            # Option to save configuration
            if args.save_config or yes_no_prompt("\nSave this configuration for future use?", "no"):
                menu_nav.stop_if_answers_refused()      # no saved answers after a refused one
                if args.options_file:
                    # Use specified filename without prompting
                    save_d3_config(shared_config, args.options_file)
                    ui.ok(f"Configuration saved to {args.options_file}")
                else:
                    save_d3_options_prompt(shared_config, skip_prompt=True)
        
        # Process each file. generate_d3 returns None when no deck was written
        # (missing wavefunction, incomplete configuration); the loop must not
        # report success for those files.
        failed = []
        for out_file in out_files:
            print()
            ui.rule(f"Processing: {out_file}")
            generator = D3Generator(str(out_file), calc_type, args.output_dir, args.reference,
                                    base_name=planned.get(str(Path(out_file).resolve())))
            if generator.generate_d3(shared_config) is None:
                failed.append(out_file)
                if getattr(generator, "missing_wavefunction", None):
                    ui.err(NO_WAVEFUNCTION.format(name=generator.missing_wavefunction))
            else:
                _record_deck(generator, planned, said)

        if failed:
            print()
            ui.err(f"No D3 file generated for {len(failed)} of {len(out_files)} file(s):")
            for failed_file in failed:
                ui.err(f"  - {failed_file}")
            if len(failed) == len(out_files):
                # Nothing at all was produced: exit non-zero so callers that
                # gate on the return code see the failure.
                sys.exit(1)

    else:
        # Interactive mode
        if args.input:
            input_file = args.input
        else:
            input_file = input("Enter CRYSTAL output file path: ").strip()
        
        input_path = Path(input_file)
        
        # Check if the input exists
        if not input_path.exists():
            ui.err(f"Error: File or directory not found: {input_file}")
            return
        
        # Check if it's a directory
        if input_path.is_dir():
            # Look for .out files in the directory
            out_files = list(input_path.glob('*.out'))
            if not out_files:
                ui.err(f"Error: No CRYSTAL output files (.out) found in directory: {input_path}")
                ui.err("Please specify a CRYSTAL output file (e.g., material.out) or a directory containing .out files.")
                return
            else:
                # Process all files in the directory
                print()
                ui.info(f"Found {len(out_files)} output {'file' if len(out_files) == 1 else 'files'} "
                        f"in {input_path.name}:")
                for f in sorted(out_files)[:10]:  # Show first 10
                    ui.info(f"  - {f.name}")
                if len(out_files) > 10:
                    ui.info(f"  ... and {len(out_files) - 10} more")
                
                # Get calculation type
                if not args.calc_type:
                    print()
                    print("Select calculation type for all files:")
                    print("1: BAND - Electronic band structure")
                    print("2: DOSS - Density of states")
                    print("3: TRANSPORT - Transport properties")
                    print("4: CHARGE - Charge density")
                    print("5: POTENTIAL - Electrostatic potential")
                    print("6: CHARGE+POTENTIAL - Combined calculation")
                    print("7: ORBITALS - Orbitals as Molden files")
                    print("8: COOP - Bonding populations (COOP/COHP)")
                    print("9: XFAC - X-ray structure factors and diffraction")
                    print("10: SPOLBP - Spontaneous polarization (Berry phase)")

                    choice = input("\nSelect type (1-10): ").strip()
                    calc_types = {
                        "1": "BAND", "2": "DOSS", "3": "TRANSPORT",
                        "4": "CHARGE", "5": "POTENTIAL", "6": "CHARGE+POTENTIAL",
                        "7": "ORBITALS", "8": "COOP", "9": "XFAC", "10": "SPOLBP"
                    }
                    while choice not in calc_types:
                        # Re-prompt instead of silently defaulting a typo to BAND
                        # (same contract as the single-file path).
                        menu_nav.note_refused()
                        ui.warn(f"  '{choice}' is not a valid choice; enter a number 1-10.")
                        choice = input("Select type (1-10): ").strip()
                    calc_type = calc_types[choice]
                else:
                    calc_type = args.calc_type
                planned = _plan_names(out_files, calc_type, args)
                said = set()

                # Ask about shared settings if more than one file
                shared_config = None
                if len(out_files) > 1:
                    print()
                    ui.info("Multiple files detected. Use shared settings for all files?")
                    use_shared = yes_no_prompt("Use same configuration for all files?", "yes")

                    if use_shared:
                        print()
                        ui.rule("Configuring shared settings for all files")
                        # Use first file as reference for getting structure info
                        first_file = str(out_files[0])
                        temp_generator = D3Generator(first_file, calc_type, args.output_dir, args.reference,
                                                     base_name=planned.get(str(Path(first_file).resolve())))
                        shared_config = temp_generator.generate_d3()
                        if shared_config:
                            _record_deck(temp_generator, planned, said)
                            print()
                            ui.ok("Shared settings configured")

                            # Option to save configuration
                            if yes_no_prompt("\nSave this configuration for future use?", "no"):
                                save_d3_options_prompt(shared_config, skip_prompt=True)
                        else:
                            # No config came back (no wavefunction for the
                            # reference file, or the settings were abandoned).
                            # Say so instead of silently dropping into per-file
                            # configuration for every file.
                            print()
                            ui.warn("Shared settings were not configured; "
                                    "configuring each file individually.")

                # Process all files
                print()
                ui.info(f"Processing {len(out_files)} files...")
                failed = []
                for out_file in sorted(out_files):
                    print()
                    ui.rule(f"Processing: {out_file.name}")
                    generator = D3Generator(str(out_file), calc_type, args.output_dir, args.reference,
                                            base_name=planned.get(str(Path(out_file).resolve())))

                    if shared_config:
                        # the shared settings were answered on stdin: so are
                        # this file's own questions (map plane, points)
                        config = generator.generate_d3(shared_config, answers_on_stdin=True)
                    else:
                        # Interactive configuration for each file
                        config = generator.generate_d3()
                    if config is None:
                        failed.append(out_file.name)
                    else:
                        _record_deck(generator, planned, said)

                print()
                ui.rule()
                if failed:
                    ui.err(f"No D3 file generated for: {', '.join(failed)}")
                ui.ok(f"Completed processing {len(out_files) - len(failed)} of "
                      f"{len(out_files)} files")
                return
        elif not input_path.is_file():
            ui.err(f"Error: {input_path} is not a valid file.")
            ui.err("Please specify a CRYSTAL output file (e.g., material.out).")
            return
        elif not input_path.suffix.lower() in ['.out', '.log']:
            ui.warn(f"Warning: {input_path.name} may not be a CRYSTAL output file.")
            ui.warn("CRYSTAL output files typically have .out or .log extensions.")
        
        # If we're in batch mode (directory was provided), skip single-file processing
        if not (hasattr(args, 'batch') and args.batch and input_file is None):
            # Single file processing.
            # A config file carries its own calculation_type. Load it ONCE here and
            # reuse it for both calc-type resolution and generation -- it was
            # previously loaded twice (a 'peek' plus the load below), printing the
            # "Loaded D3 configuration..." banner twice. (The peek originally fixed
            # an EOFError when applying a saved config non-interactively.)
            config = None
            if args.config_file:
                config = load_d3_config(args.config_file)
                if not config:
                    ui.err(f"Failed to load configuration from {args.config_file}")
                    sys.exit(1)
                if not args.calc_type and config.get('calculation_type'):
                    args.calc_type = config['calculation_type']

            if not args.calc_type:
                print()
                print("Select calculation type:")
                print("1: BAND - Electronic band structure")
                print("2: DOSS - Density of states")
                print("3: TRANSPORT - Transport properties (Boltzmann)")
                print("4: CHARGE - Charge density (3D or 2D)")
                print("5: POTENTIAL - Electrostatic potential")
                print("6: CHARGE+POTENTIAL - Combined calculation")
                print("7: ORBITALS - Orbitals as Molden files")
                print("8: COOP - Bonding populations (COOP/COHP)")
                print("9: XFAC - X-ray structure factors and diffraction")
                print("10: SPOLBP - Spontaneous polarization (Berry phase)")

                calc_types = {
                    "1": "BAND", "2": "DOSS", "3": "TRANSPORT",
                    "4": "CHARGE", "5": "POTENTIAL", "6": "CHARGE+POTENTIAL",
                    "7": "ORBITALS", "8": "COOP", "9": "XFAC", "10": "SPOLBP"
                }
                choice = input("\nSelect type (1-10): ").strip()
                while choice not in calc_types:
                    # Re-prompt instead of silently defaulting a typo to BAND, which
                    # would generate the wrong property calculation with no warning.
                    menu_nav.note_refused()
                    ui.warn(f"  '{choice}' is not a valid choice; enter a number 1-10.")
                    choice = input("Select type (1-10): ").strip()
                calc_type = calc_types[choice]
            else:
                calc_type = args.calc_type

            # Validate / summarize the already-loaded config.
            if config:
                print_d3_config_summary(config)
                is_valid, errors = validate_d3_config(config)
                if not is_valid:
                    ui.err("Configuration validation errors:")
                    for error in errors:
                        ui.err(f"  - {error}")
                    # exit non-zero: callers (workflow engine) detect failure
                    # by exit code / missing output, not by parsing stderr
                    sys.exit(1)
                # Override calc_type from config if present
                if "calculation_type" in config:
                    calc_type = config["calculation_type"]
            
            planned = _plan_names([input_file], calc_type, args)
            generator = D3Generator(input_file, calc_type, args.output_dir, args.reference,
                                    base_name=planned.get(str(Path(input_file).resolve())))

            # Generate D3 file with config if available
            if config:
                result = generator.generate_d3(config)
            else:
                # Interactive configuration
                config = generator.generate_d3()
                result = config

                # Option to save configuration
                if args.save_config and config:
                    menu_nav.stop_if_answers_refused()      # no saved answers after a refused one
                    if args.options_file:
                        # Use specified filename without prompting
                        save_d3_config(config, args.options_file)
                        ui.ok(f"Configuration saved to {args.options_file}")
                    else:
                        save_d3_options_prompt(config, skip_prompt=True)

            _record_deck(generator, planned, set())
            if result is None:
                # No D3 file was written. The workflow executor gates on the
                # exit code alone, so returning 0 here reports a success that
                # never happened.
                if getattr(generator, "missing_wavefunction", None):
                    # --non-interactive without the wavefunction: a refusal, one line (U-350)
                    ui.err(NO_WAVEFUNCTION.format(name=generator.missing_wavefunction))
                    sys.exit(2)
                ui.err("No D3 file was generated.")
                sys.exit(1)


if __name__ == "__main__":
    main()