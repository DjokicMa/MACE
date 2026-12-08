#!/usr/bin/env python3
"""
Advanced Electronic Structure Analyzer for CRYSTAL Calculations
===============================================================
Analyzes BAND.DAT and DOSS.DAT files to calculate real effective masses,
accurate electronic classification, and transport properties.

Based on DOS analysis algorithms for metal/semimetal/semiconductor classification
and band structure analysis for effective mass calculation.

Usage:
    from advanced_electronic_analyzer import AdvancedElectronicAnalyzer
    analyzer = AdvancedElectronicAnalyzer()
    results = analyzer.analyze_material(band_file, doss_file)
"""

import sys
import numpy as np
import re
import threading
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Single-sourced full-precision constants (fallback keeps this standalone-runnable).
try:
    from mace.constants import HARTREE_TO_EV, BOHR_TO_ANGSTROM
except ImportError:
    HARTREE_TO_EV = 27.211386245988
    BOHR_TO_ANGSTROM = 0.529177210903


def fermi_dos_per_atom_of(E: np.ndarray, g: np.ndarray, n_atoms: Optional[int]) -> Optional[float]:
    """N(E_F) in states/eV/atom: the total DOS (states/Ha/cell, both spins;
    ``read_dos_data``) averaged over E_F +- property_keys.FERMI_DOS_WINDOW_EV
    (interpolated, so a coarse grid gives a value too) and divided by the
    atoms of the cell. None without a DOS that reaches E_F or an atom count.
    The one value that decides metal or semimetal (property_keys.classify_gapless)."""
    from mace.utils.property_keys import FERMI_DOS_WINDOW_EV
    if not n_atoms or len(E) < 2 or len(E) != len(g):
        return None
    E_ev = np.asarray(E, float) * HARTREE_TO_EV
    if not E_ev[0] <= 0.0 <= E_ev[-1]:
        return None
    xs = np.linspace(-FERMI_DOS_WINDOW_EV, FERMI_DOS_WINDOW_EV, 41)
    g_ev = np.clip(np.asarray(g, float), 0.0, None) / HARTREE_TO_EV
    return float(np.interp(xs, E_ev, g_ev).mean()) / int(n_atoms)


def fermi_dos_per_atom(doss_file: Path, n_atoms: Optional[int]) -> Optional[float]:
    """N(E_F) in states/eV/atom of a DOSS.DAT (fermi_dos_per_atom_of)."""
    E, g = AdvancedElectronicAnalyzer().read_dos_data(Path(doss_file))
    return fermi_dos_per_atom_of(E, g, n_atoms)


def atoms_per_cell(properties: Optional[Dict[str, Any]], content: Optional[str]) -> Optional[int]:
    """Atoms of the (primitive) cell the DOS is per: atoms_in_unit_cell, else
    the "N. OF ATOMS PER CELL" a BAND or DOSS output prints."""
    n = (properties or {}).get('atoms_in_unit_cell')
    if n:
        return int(n)
    m = re.search(r'N\. OF ATOMS PER CELL\s+(\d+)', content or '')
    return int(m.group(1)) if m else None


def _band_rows(band_file):
    """(k abscissae, rows, NKPT, NSPIN, panel ends) of a BAND.DAT, for
    AdvancedElectronicAnalyzer.read_band_data: the rows (bands in Hartree, the
    k column dropped) are a 2-D float64 array when they all have one width,
    else the lists of floats they always were (np.array of them then raises,
    as it did)."""
    import io
    from mace.utils.dat_text import read_text
    rows = []
    nkpt = nspin = 0
    panel_ends = []
    # one read of the file per extraction (dat_text)
    with io.StringIO(read_text(band_file)) as fh:
        nbnd = 0
        npanel = 0
        pending = None
        for line in fh:
            if line.startswith('#'):
                tok = line.lstrip('#').split()
                # '# NPANEL n' is followed by the n+1 segment ends
                # (1-based k index and label)
                if 'NPANEL' in tok and not panel_ends:
                    try:
                        npanel = int(tok[tok.index('NPANEL') + 1])
                    except (ValueError, IndexError):
                        npanel = 0
                    continue
                if npanel and len(panel_ends) < npanel + 1 and tok and tok[0].isdigit():
                    panel_ends.append(int(tok[0]))
                    continue
                if 'NBND' in tok:
                    try:
                        nbnd = int(tok[tok.index('NBND') + 1])
                    except (ValueError, IndexError):
                        pass
                for key in ('NKPT', 'NSPIN'):
                    if key in tok:
                        try:
                            val = int(tok[tok.index(key) + 1])
                        except (ValueError, IndexError):
                            continue
                        if key == 'NKPT':
                            nkpt = nkpt or val
                        else:
                            nspin = nspin or val
                continue
            # Skip comments and empty lines
            if line.startswith('@') or not line.strip():
                continue

            try:
                vals = np.fromiter(map(float, line.split()), float)
            except ValueError:
                continue
            if pending is not None:
                vals = np.concatenate((pending, vals))
            # CRYSTAL wraps a k-point row after 1000 fields
            # (NBND >= 1000): keep reading until the row is whole
            if nbnd and len(vals) < nbnd + 1:
                pending = vals
                continue
            pending = None
            if len(vals) >= 2:
                rows.append(vals)

    if rows and len({len(row) for row in rows}) == 1:
        table = np.array(rows)
        return table[:, 0].copy(), table[:, 1:], nkpt, nspin, panel_ends
    return ([float(row[0]) for row in rows], [row[1:].tolist() for row in rows],
            nkpt, nspin, panel_ends)


# the parsed rows of the last few BAND.DATs: mace.transport.mass reads each
# file three more times after the extractor. Keyed by the real path, mtime and
# size (a rewritten file is parsed again); the Fermi shift and all after it run
# on every call (the sibling .out can change). The arrays kept are read-only
# and never reach a caller: read_band_data returns new arrays (np.array, the
# shifted copy) and a fresh panel_ends list.
_BAND_MEMO: Dict[Tuple[str, int, int], tuple] = {}
_BAND_MEMO_LOCK = threading.Lock()      # the GUI server is threaded
_BAND_MEMO_MAX = 4                      # files
_BAND_MEMO_BYTES = 256 * 2 ** 20        # of arrays


def _band_memo_key(band_file):
    import os
    try:
        path = os.path.realpath(band_file)
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None                     # never cached: _band_rows reports it
    return path, st.st_mtime_ns, st.st_size


def _band_rows_memo(band_file):
    """_band_rows, parsed once per unchanged file (at most _BAND_MEMO_MAX files and
    _BAND_MEMO_BYTES of arrays, least recently used dropped first)."""
    key = _band_memo_key(band_file)
    if key is not None:
        with _BAND_MEMO_LOCK:
            hit = _BAND_MEMO.pop(key, None)
            if hit is not None:
                _BAND_MEMO[key] = hit           # now the most recently used
        if hit is not None:
            k, rows, nkpt, nspin, ends = hit
            return k, rows, nkpt, nspin, list(ends)
    parsed = _band_rows(band_file)
    k, rows = parsed[0], parsed[1]
    if key is not None and isinstance(rows, np.ndarray) and k.nbytes + rows.nbytes <= _BAND_MEMO_BYTES:
        k, rows = k.copy(), rows.copy()
        k.setflags(write=False)
        rows.setflags(write=False)
        with _BAND_MEMO_LOCK:
            _BAND_MEMO.pop(key, None)
            _BAND_MEMO[key] = (k, rows, parsed[2], parsed[3], tuple(parsed[4]))
            while (len(_BAND_MEMO) > _BAND_MEMO_MAX or
                   sum(e[0].nbytes + e[1].nbytes for e in _BAND_MEMO.values()) > _BAND_MEMO_BYTES):
                del _BAND_MEMO[next(iter(_BAND_MEMO))]
    return parsed


class AdvancedElectronicAnalyzer:
    """Advanced electronic structure analysis using CRYSTAL BAND and DOSS data."""
    
    # Hartree above E_F up to which a band's maximum still counts as occupied
    OCCUPIED_TOL = 1e-3

    def __init__(self):
        self.ha_to_ev = HARTREE_TO_EV  # Hartree to eV conversion
        self.bohr_to_angstrom = BOHR_TO_ANGSTROM  # Bohr to Angstrom conversion
        
    def read_dos_data(self, doss_file: Path) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read DOSS.DAT file and return energies and total DOS.
        
        Returns:
            E: Energy array in Hartree (relative to Fermi level = 0)
            g: Total DOS array in states/Ha/cell, the spin channels summed

        Read by DatFileProcessor's DOSS.DAT parser: CRYSTAL wraps a record
        with many projections over several lines, and repeats the energy
        grid per spin channel (beta DOS negative). Line by line, a 1002-point
        file of 26 projections and 2 spins read as 4008 points.
        """
        try:
            try:
                from mace.utils.dat_file_processor import DatFileProcessor
            except ImportError:
                from dat_file_processor import DatFileProcessor
            from mace.utils.dat_text import read_text
            dat = DatFileProcessor()._parse_doss_dat_content(read_text(doss_file))
        except FileNotFoundError:
            print(f"Warning: DOSS file not found: {doss_file}")
            return np.array([]), np.array([])
        except Exception as e:
            print(f"Warning: Error reading DOSS file {doss_file}: {e}")
            return np.array([]), np.array([])

        energies = np.asarray(dat.get('energy_points') or [], float)
        total = np.asarray(dat.get('total_dos') or [], float)
        nspin = max(int(dat.get('num_spins') or 1), 1)
        if len(energies) == 0 or len(energies) != len(total) or len(energies) % nspin:
            return np.array([]), np.array([])
        n = len(energies) // nspin
        E = energies[:n]
        # total DOS = sum of the spin channels' (absolute) total columns
        g = np.abs(total.reshape(nspin, n)).sum(axis=0)
        return E, g
    
    def read_band_data(self, band_file: Path) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """
        Read BAND.DAT file and return band edge information.
        
        Returns:
            Ev_max: Valence band maximum in Hartree
            Ec_min: Conduction band minimum in Hartree  
            k_points: k-point coordinates
            energies: Energy bands at each k-point

        The edges are by band, not by the sign of each eigenvalue: CRYSTAL
        puts E_F at the valence-band top, which can sit a few micro-Hartree
        above 0 (taking every E > 0 as a conduction state gave a molecule's
        7.8 eV gap as 0.16 eV). Per spin block the occupied bands are counted
        from the run's electrons (mace.transport.mass.occupied_counts; hBN's
        valence top lies 75 meV above E_F at K); without a count, a band whose
        maximum is at most OCCUPIED_TOL above E_F is occupied. VBM is the
        highest occupied level, CBM the lowest level of the other bands
        (below VBM for a band crossing E_F, a metal).
        """
        Ev_max = -np.inf
        Ec_min = np.inf
        self._band_layout = None
        
        try:
            k_points, all_energies, nkpt, nspin, panel_ends = _band_rows_memo(band_file)
        except FileNotFoundError:
            print(f"Warning: BAND file not found: {band_file}")
            return -np.inf, np.inf, np.array([]), np.array([])
        except Exception as e:
            print(f"Warning: Error reading BAND file {band_file}: {e}")
            return -np.inf, np.inf, np.array([]), np.array([])

        # Band edges per spin block (the k path is written once per spin)
        if isinstance(all_energies, np.ndarray):
            arr = all_energies
            # E - E_F with the Fermi level fermi_level trusts (CRYSTAL's placeholder -1.0 replaced)
            from mace.utils import fermi_level
            fl = fermi_level.band_fermi(band_file)
            if not fl.known and fermi_level.is_placeholder(fl.file_au):
                print(f"Warning: {Path(band_file).name}: {fl.note}")
                return -np.inf, np.inf, np.array([]), np.array([])
            arr = arr + fl.shift_au
            all_energies = arr
            blocks = (np.split(arr, nspin) if nspin > 1 and nkpt and len(arr) == nkpt * nspin
                      else [arr])
            from mace.transport import mass
            masks = mass.occupied_masks(blocks, mass.occupied_counts(band_file), self.OCCUPIED_TOL)
            for block, occupied in zip(blocks, masks):
                if occupied.any():
                    Ev_max = max(Ev_max, float(block[:, occupied].max()))
                if (~occupied).any():
                    Ec_min = min(Ec_min, float(block[:, ~occupied].min()))
            # where the spin blocks and path segments are, for the
            # effective-mass fit (calculate_effective_mass)
            self._band_layout = {'nkpt': nkpt, 'nspin': nspin, 'panel_ends': panel_ends,
                                 'nrows': len(arr)}
            
        return Ev_max, Ec_min, np.array(k_points), np.array(all_energies)
    
    def classify_electronic_behavior(self, E: np.ndarray, g: np.ndarray, 
                                   Ev_max: float, Ec_min: float,
                                   n_atoms: Optional[int] = None) -> Dict[str, Any]:
        """
        Classify electronic behavior: the gap of the band structure
        (property_keys.classify_gap) and, for a gapless one with a DOS and the
        cell's atom count, metal or semimetal by N(E_F) per atom
        (property_keys.classify_gapless, the rule of band_path_gap_type).

        Earlier, a gapless system was a semimetal when the DOS at the grid
        point nearest E_F was below 5% of the mean nonzero DOS of the whole
        DOSS window: a scale set by the window and the basis set's virtual
        states, not by the material (two FSI-doped four-layer graphenes with
        N(E_F) 0.012 and 0.016 states/eV/atom came out semimetal and metal).
        """
        have_dos = len(E) > 0 and len(g) > 0
        have_band = Ev_max != -np.inf and Ec_min != np.inf
        if not have_dos and not have_band:
            return {
                'electronic_classification': 'unknown',
                'gap_hartree': 0.0,
                'gap_ev': 0.0,
                'dos_at_fermi': 0.0,
                'dos_threshold': 0.0,
                'classification_method': 'no_dos_data'
            }
        
        from mace.utils.property_keys import SEMIMETAL_DOS_PER_ATOM, classify_gapless
        g_Ef = g_mean = g_crit = n_ef = None
        if have_dos:
            # Find DOS at Fermi level (E = 0)
            Ef_index = np.argmin(np.abs(E))
            g_Ef = g[Ef_index]
            g_positive = g[g > 0]
            g_mean = g_positive.mean() if len(g_positive) > 0 else 0.0
            # N(E_F) per atom and the threshold per cell (states/Ha/cell)
            n_ef = fermi_dos_per_atom_of(E, g, n_atoms)
            if n_atoms:
                g_crit = SEMIMETAL_DOS_PER_ATOM * int(n_atoms) * self.ha_to_ev
        
        # The gap comes from the band structure only. One read off the DOS
        # is not the material's: CRYSTAL puts E_F on a molecule's broadened
        # HOMO peak (DOS on both sides of it), and a DOSS band range leaves
        # states out (an empty window that is no gap). With the DOS alone
        # neither a gap nor a classification is reported.
        gap = None
        gap_source = None
        classification = None
        dos_decided = False
        if have_band:
            gap = max(Ec_min - Ev_max, 0.0)  # bands overlapping E_F: none
            gap_source = "band_structure"
            # the database's one scheme (property_keys.classify_gap)
            from mace.utils.property_keys import classify_gap
            classification = classify_gap(gap * self.ha_to_ev)
            if classification == "metal" and n_ef is not None:
                # metal vs semimetal needs the DOS at E_F (per atom)
                classification = classify_gapless(n_ef)
                dos_decided = True
        
        return {
            'electronic_classification': classification,
            'gap_hartree': gap,
            'gap_ev': gap * self.ha_to_ev if gap is not None else None,
            'dos_at_fermi': g_Ef,
            'fermi_dos_per_atom': n_ef,
            'dos_threshold': g_crit,
            'dos_mean': g_mean,
            'gap_source': gap_source,
            'classification_method': 'dos_band_analysis',
            'semimetal_dos_per_atom': SEMIMETAL_DOS_PER_ATOM,
            'classified_by_dos': dos_decided,
        }
    
    def calculate_effective_mass(self, k_points: np.ndarray, energies: np.ndarray,
                               Ev_max: float, Ec_min: float) -> Dict[str, Any]:
        """
        Calculate effective masses from band structure curvature.
        
        Uses second derivative d²E/dk² near band edges. A quick estimate
        (real_*_effective_mass): one band, along the path's direction at the
        edge. The accurate masses are mace/transport/mass.py's m_c and m_d
        (effective_mass_*_mc / _md: every degenerate band and equivalent
        valley, several directions, an energy window and an R² check).
        """
        effective_mass_results = {}
        
        if len(k_points) == 0 or len(energies) == 0:
            return {
                'electron_effective_mass': None,
                'hole_effective_mass': None,
                'calculation_method': 'no_band_data'
            }
        
        try:
            # Find bands closest to Fermi level
            all_bands = energies.flatten()
            
            # Electron effective mass (conduction band minimum)
            if Ec_min != np.inf:
                electron_mass = self._calculate_band_curvature(k_points, energies, Ec_min, 'electron')
            else:
                electron_mass = None
            
            # Hole effective mass (valence band maximum)  
            if Ev_max != -np.inf:
                hole_mass = self._calculate_band_curvature(k_points, energies, Ev_max, 'hole')
            else:
                hole_mass = None
            
            # Calculate average effective mass
            if electron_mass is not None and hole_mass is not None:
                avg_mass = (electron_mass * hole_mass) ** 0.5
            elif electron_mass is not None:
                avg_mass = electron_mass
            elif hole_mass is not None:
                avg_mass = hole_mass
            else:
                avg_mass = None
            
            return {
                'electron_effective_mass': electron_mass,
                'hole_effective_mass': hole_mass,
                'average_effective_mass': avg_mass,
                'calculation_method': 'band_curvature',
                'band_points_analyzed': len(k_points)
            }
            
        except Exception as e:
            print(f"Warning: Error calculating effective mass: {e}")
            return {
                'electron_effective_mass': None,
                'hole_effective_mass': None,
                'calculation_method': 'calculation_failed'
            }
    
    # k half-width of the effective-mass fit window (bohr^-1)
    MASS_FIT_HALF_WIDTH = 0.05
    # bands within this of the edge energy at its k are degenerate (Ha;
    # BAND.DAT prints energies to 1e-5)
    MASS_DEGENERACY_TOL = 2e-5

    def _band_blocks_and_segments(self, n_rows: int):
        """Row ranges of the spin blocks and, inside a block, the path
        segments (inclusive 0-based ends; neighboring segments share their
        end point) as read from the BAND.DAT header; one block / one segment
        when the header does not describe ``n_rows`` rows."""
        layout = getattr(self, '_band_layout', None) or {}
        nkpt, nspin = layout.get('nkpt') or 0, layout.get('nspin') or 1
        if layout.get('nrows') != n_rows or not nkpt or nkpt * max(nspin, 1) != n_rows:
            return [(0, n_rows)], [(0, n_rows - 1)]
        blocks = [(i * nkpt, (i + 1) * nkpt) for i in range(max(nspin, 1))]
        ends = [e - 1 for e in layout.get('panel_ends') or [] if 1 <= e <= nkpt]
        ends = sorted(set([0] + ends + [nkpt - 1]))
        segments = list(zip(ends, ends[1:])) or [(0, nkpt - 1)]
        return blocks, segments

    def _fit_curvature(self, k: np.ndarray, E: np.ndarray, i: int, lo: int, hi: int):
        """d2E/dk2 at k[i] from a least-squares quadratic over the points of
        segment [lo, hi] within MASS_FIT_HALF_WIDTH of k[i]. With points on
        both sides a free quadratic is fitted; at a segment end the one-sided
        form E = E0 + a (k - k0)^2 with k0 = k[i]."""
        idx = np.arange(lo, hi + 1)
        dk = k[idx] - k[i]
        near = idx[np.abs(dk) <= self.MASS_FIT_HALF_WIDTH + 1e-12]
        left, right = near[near < i], near[near > i]
        # a coarse path: at least the two nearest points each available side
        if len(left) < 2:
            left = idx[idx < i][-2:]
        if len(right) < 2:
            right = idx[idx > i][:2]
        pts = np.concatenate([left, [i], right])
        x = k[pts] - k[i]
        y = E[pts]
        if len(left) and len(right):
            if len(pts) < 3:
                return None
            return 2.0 * float(np.polyfit(x, y, 2)[0])
        if len(pts) < 2:
            return None
        A = np.column_stack([np.ones_like(x), x * x])
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        return 2.0 * float(coef[1])

    def _calculate_band_curvature(self, k_points: np.ndarray, energies: np.ndarray, 
                                target_energy: float, carrier_type: str) -> Optional[float]:
        """
        Effective mass at the band edge from a least-squares fit of the band.

        m* = hbar^2 / (d2E/dk2); in atomic units (E in Ha, k in bohr^-1)
        m* = 1 / |d2E/dk2| in units of m_e. The edge is located in the first
        spin block holding it; the fit stays inside that block and inside the
        path segment(s) the extremum lies on (an extremum on a segment end,
        e.g. Gamma at a kink, is fitted one-sided on each neighboring
        segment and the curvatures averaged). Of degenerate bands at the
        edge, the one staying nearest the gap (the flattest, e.g. the heavy
        hole) is taken.
        """
        try:
            k_points = np.asarray(k_points, float)
            energies = np.asarray(energies, float)
            if energies.ndim != 2 or len(k_points) != energies.shape[0]:
                return None
            blocks, segments = self._band_blocks_and_segments(len(k_points))
            for b0, b1 in blocks:
                block = energies[b0:b1]
                kk = k_points[b0:b1]
                diff = np.abs(block - target_energy)
                i, band = np.unravel_index(np.argmin(diff), diff.shape)
                # the edge energy comes from these arrays: the block holding it
                # matches exactly (0.01 Ha took a block whose own edge is up to
                # 0.27 eV away, e.g. the other spin of a magnet)
                if diff[i, band] > 1e-6:
                    continue
                degenerate = np.flatnonzero(
                    np.abs(block[i] - block[i, band]) <= self.MASS_DEGENERACY_TOL)
                on = [(lo, hi) for lo, hi in segments if lo <= i <= hi]
                masses = []
                for bnd in degenerate:
                    curv = [self._fit_curvature(kk, block[:, bnd], i, lo, hi) for lo, hi in on]
                    curv = [c for c in curv if c is not None]
                    if not curv:
                        continue
                    c = float(np.mean(curv))
                    if abs(c) > 1e-10:
                        masses.append(1.0 / abs(c))
                if not masses:
                    return None
                # the flattest of the degenerate bands is the edge band
                effective_mass = max(masses)
                # Sanity check: effective mass should be reasonable (0.01 to 10 m_e)
                if 0.01 <= effective_mass <= 10.0:
                    return effective_mass
                return None
            return None
            
        except Exception as e:
            print(f"Warning: Error in band curvature calculation: {e}")
            return None
    
    def calculate_transport_properties(self, classification_results: Dict, 
                                     effective_mass_results: Dict) -> Dict[str, Any]:
        """
        Calculate transport properties based on classification and effective masses.
        """
        transport_props = {}
        
        # Get classification and masses
        classification = classification_results.get('electronic_classification', 'unknown')
        gap_ev = classification_results.get('gap_ev', 0.0)
        electron_mass = effective_mass_results.get('electron_effective_mass')
        hole_mass = effective_mass_results.get('hole_effective_mass')
        
        # Mobility calculation (Drude model approximation)
        # μ = qτ/m* where τ is scattering time
        # Assume scattering time ~1e-14 s for order of magnitude (set for the
        # hole mobility too: a hole mass without an electron one raised)
        scattering_time = 1e-14  # seconds
        elementary_charge = 1.602e-19  # Coulombs
        if electron_mass is not None and electron_mass > 0:
            electron_mass_kg = electron_mass * 9.109e-31  # kg
            
            electron_mobility = (elementary_charge * scattering_time / electron_mass_kg) * 1e4  # cm²/(V·s)
            transport_props['electron_mobility_estimate'] = electron_mobility
        
        if hole_mass is not None and hole_mass > 0:
            hole_mass_kg = hole_mass * 9.109e-31  # kg
            hole_mobility = (elementary_charge * scattering_time / hole_mass_kg) * 1e4  # cm²/(V·s)
            transport_props['hole_mobility_estimate'] = hole_mobility
        
        # Conductivity classification
        if classification == 'metal':
            transport_props['conductivity_type'] = 'high'
            transport_props['conductivity_estimate'] = 'metallic'
        elif classification == 'semimetal':
            transport_props['conductivity_type'] = 'moderate'
            transport_props['conductivity_estimate'] = 'semimetallic'
        elif classification == 'semiconductor':
            if gap_ev < 1.0:
                transport_props['conductivity_type'] = 'moderate'
            elif gap_ev < 3.0:
                transport_props['conductivity_type'] = 'low'
            else:
                transport_props['conductivity_type'] = 'very_low'
            transport_props['conductivity_estimate'] = 'semiconducting'
        elif classification == 'insulator':
            transport_props['conductivity_type'] = 'very_low'
            transport_props['conductivity_estimate'] = 'insulating'
        
        # Seebeck coefficient estimation
        if gap_ev is not None:
            transport_props['seebeck_coefficient_estimate'] = gap_ev * 80  # μV/K (rough estimate)
        
        return transport_props
    
    def analyze_material(self, band_file: Optional[Path] = None, 
                        doss_file: Optional[Path] = None,
                        n_atoms: Optional[int] = None) -> Dict[str, Any]:
        """
        Complete electronic structure analysis using BAND and DOSS data.
        ``n_atoms``: atoms of the cell (metal or semimetal needs N(E_F) per atom).
        
        Returns comprehensive dictionary with all electronic properties.
        """
        results = {
            'analysis_method': 'advanced_band_dos_analysis',
            'files_analyzed': {
                'band_file': str(band_file) if band_file else None,
                'doss_file': str(doss_file) if doss_file else None
            }
        }
        
        # Initialize default values
        E, g = np.array([]), np.array([])
        Ev_max, Ec_min = -np.inf, np.inf
        k_points, energies = np.array([]), np.array([])
        
        # Read DOS data if available
        if doss_file and doss_file.exists():
            E, g = self.read_dos_data(doss_file)
            results['dos_data_available'] = len(E) > 0
            if len(E) > 0:
                results['dos_energy_range'] = [float(E.min()), float(E.max())]
                results['dos_points'] = len(E)
        
        # Read BAND data if available
        if band_file and band_file.exists():
            Ev_max, Ec_min, k_points, energies = self.read_band_data(band_file)
            results['band_data_available'] = len(k_points) > 0
            if len(k_points) > 0:
                # the k points of the path, once: a spin-polarized file writes them once per spin block
                lay = self._band_layout or {}
                nk, ns = lay.get('nkpt') or 0, lay.get('nspin') or 1
                results['band_k_points'] = int(nk) if ns > 1 and nk * ns == len(k_points) else len(k_points)
                results['band_structure_range'] = [float(k_points.min()), float(k_points.max())]
        
        # Electronic classification
        classification_results = self.classify_electronic_behavior(E, g, Ev_max, Ec_min, n_atoms)
        results.update(classification_results)
        
        # Effective mass calculation: only across a band gap. For a metal or
        # semimetal (bands crossing E_F: CBM at or below the VBM, or no gap by
        # the classification) a band-edge curvature means nothing, and it fed
        # the Drude mobilities (Fe stored a hole mass of 7.18).
        gapped = (classification_results.get('electronic_classification')
                  in ('semiconductor', 'insulator')
                  and Ev_max != -np.inf and Ec_min != np.inf and Ec_min > Ev_max)
        if gapped:
            effective_mass_results = self.calculate_effective_mass(k_points, energies, Ev_max, Ec_min)
        else:
            effective_mass_results = {
                'electron_effective_mass': None,
                'hole_effective_mass': None,
                'average_effective_mass': None,
                'calculation_method': 'not_applicable_no_band_gap',
            }
        results.update(effective_mass_results)
        
        # Transport properties
        transport_results = self.calculate_transport_properties(classification_results, effective_mass_results)
        results.update(transport_results)
        
        # Additional derived properties
        results['is_semimetal'] = classification_results.get('electronic_classification') == 'semimetal'
        results['has_real_effective_mass'] = (effective_mass_results.get('electron_effective_mass') is not None or 
                                            effective_mass_results.get('hole_effective_mass') is not None)
        
        return results


def main():
    """Command line interface for testing."""
    if len(sys.argv) == 3:
        # Both BAND and DOSS files provided
        band_file = Path(sys.argv[1])
        doss_file = Path(sys.argv[2])
    elif len(sys.argv) == 2:
        # Only one file provided - determine type
        input_file = Path(sys.argv[1])
        if 'BAND' in input_file.name.upper():
            band_file = input_file
            doss_file = None
        elif 'DOSS' in input_file.name.upper():
            band_file = None
            doss_file = input_file
        else:
            print("Error: Cannot determine file type from filename")
            sys.exit(1)
    else:
        print("Usage: python advanced_electronic_analyzer.py [BAND_file] [DOSS_file]")
        print("   or: python advanced_electronic_analyzer.py <BAND_or_DOSS_file>")
        sys.exit(1)
    
    # Perform analysis
    analyzer = AdvancedElectronicAnalyzer()
    results = analyzer.analyze_material(band_file, doss_file)
    
    # Print results
    print(f"\n{'='*60}")
    print("ADVANCED ELECTRONIC STRUCTURE ANALYSIS")
    print(f"{'='*60}")
    
    print(f"Files analyzed:")
    if band_file:
        print(f"  BAND: {band_file.name}")
    if doss_file:
        print(f"  DOSS: {doss_file.name}")
    
    print(f"\nElectronic Classification: {(results.get('electronic_classification') or 'unknown').upper()}")
    if results.get('gap_ev') is not None:
        print(f"Band Gap: {results['gap_ev']:.4f} eV ({results['gap_hartree']:.4f} Ha)")
    else:
        print("Band Gap: unknown (no band structure)")
    
    if results.get('dos_data_available'):
        print(f"DOS at Fermi Level: {results.get('dos_at_fermi', 0):.3e}")
        if results.get('dos_threshold') is not None:
            print(f"DOS Threshold: {results['dos_threshold']:.3e}")
    
    if results.get('has_real_effective_mass'):
        print(f"\nEffective masses, quick estimate (one band along the path; m_e units):")
        if results.get('electron_effective_mass'):
            print(f"  Electron: {results['electron_effective_mass']:.3f}")
        if results.get('hole_effective_mass'):
            print(f"  Hole: {results['hole_effective_mass']:.3f}")
    
    if results.get('electron_mobility_estimate'):
        print(f"\nTransport Properties:")
        print(f"  Electron Mobility: {results['electron_mobility_estimate']:.1f} cm²/(V·s)")
        if results.get('hole_mobility_estimate'):
            print(f"  Hole Mobility: {results['hole_mobility_estimate']:.1f} cm²/(V·s)")
        print(f"  Conductivity Type: {results.get('conductivity_type', 'unknown')}")


if __name__ == "__main__":
    main()