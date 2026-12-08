#!/usr/bin/env python3
"""
Chemical Formula and Space Group Extractor
==========================================
Extract chemical formula and space group information from CRYSTAL files
to populate the materials table.

This module provides functions to:
1. Extract chemical formula from D12 input files
2. Extract space group from output files  
3. Extract formula from CIF files
4. Update materials table with correct information

Usage:
  from formula_extractor import extract_formula_from_d12, extract_space_group_from_output
"""

import re
import sys
from pathlib import Path
from typing import Optional, Tuple, Dict
from collections import Counter
from datetime import datetime

try:
    from mace.utils.calc_detection import deck_records_for
    from mace.utils.fast_text import ci_search
except ImportError:  # pragma: no cover - loaded as a bare module next to it
    from calc_detection import deck_records_for
    from fast_text import ci_search


# Atomic number -> element symbol (Z = 1..86 covers everything in these basis sets).
_ELEMENT_SYMBOLS = {
    1: 'H', 2: 'He', 3: 'Li', 4: 'Be', 5: 'B', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 10: 'Ne',
    11: 'Na', 12: 'Mg', 13: 'Al', 14: 'Si', 15: 'P', 16: 'S', 17: 'Cl', 18: 'Ar',
    19: 'K', 20: 'Ca', 21: 'Sc', 22: 'Ti', 23: 'V', 24: 'Cr', 25: 'Mn', 26: 'Fe', 27: 'Co', 28: 'Ni',
    29: 'Cu', 30: 'Zn', 31: 'Ga', 32: 'Ge', 33: 'As', 34: 'Se', 35: 'Br', 36: 'Kr',
    37: 'Rb', 38: 'Sr', 39: 'Y', 40: 'Zr', 41: 'Nb', 42: 'Mo', 43: 'Tc', 44: 'Ru', 45: 'Rh', 46: 'Pd',
    47: 'Ag', 48: 'Cd', 49: 'In', 50: 'Sn', 51: 'Sb', 52: 'Te', 53: 'I', 54: 'Xe',
    55: 'Cs', 56: 'Ba', 57: 'La', 58: 'Ce', 59: 'Pr', 60: 'Nd', 61: 'Pm', 62: 'Sm', 63: 'Eu', 64: 'Gd',
    65: 'Tb', 66: 'Dy', 67: 'Ho', 68: 'Er', 69: 'Tm', 70: 'Yb', 71: 'Lu',
    72: 'Hf', 73: 'Ta', 74: 'W', 75: 'Re', 76: 'Os', 77: 'Ir', 78: 'Pt', 79: 'Au', 80: 'Hg',
    81: 'Tl', 82: 'Pb', 83: 'Bi', 84: 'Po', 85: 'At', 86: 'Rn'
}

# The order a materials.db formula is written in (mace.utils.formula, shared
# with the GUI)
from mace.utils.formula import NONMETAL_ORDER as _NONMETAL_ORDER, format_formula  # noqa: E402,F401


def extract_formula_from_d12(d12_file: Path) -> Optional[str]:
    """
    Extract chemical formula from a CRYSTAL D12 input file.
    
    Args:
        d12_file: Path to .d12 file
        
    Returns:
        Chemical formula string (e.g., 'C2', 'SiO2', 'CaCO3')
    """
    # Accept str or Path: callers (e.g. the queue manager) pass plain strings,
    # which used to crash on .exists() with AttributeError.
    d12_file = Path(d12_file)
    if not d12_file.exists():
        return None
    
    try:
        with open(d12_file, 'r') as f:
            content = f.read()
    except:
        return None
    
    # A MOLECULE or POLYMER deck in a point or rod group other than 1 lists only its unique atoms: the
    # formula is that of the whole molecule or cell (the deck reader expands it)
    grouped = re.search(r'^[ \t]*(?:MOLECULE|POLYMER)[ \t]*\n[ \t]*(\d+)\b', content, re.MULTILINE | re.IGNORECASE)
    if grouped and int(grouped.group(1)) != 1:
        info = _info_from_d12(d12_file)
        if info:
            return info["cell_formula"]

    # Look for atomic numbers and coordinates in geometry section
    atoms = []

    # Atom line: atomic number followed by three coordinates. Coordinates may be
    # in scientific notation (e.g. "4.470427420056E-18"), which the old
    # "[\d.-]+" pattern could not match — it stopped at the 'E', failed the
    # line, and fell through to a whole-file scan that parsed basis-set rows as
    # atoms. The float sub-pattern below accepts the exponent form.
    _float = r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?'
    atom_pattern = r'^\s*(\d+)\s+' + _float + r'\s+' + _float + r'\s+' + _float

    def _symbol(z: int) -> Optional[str]:
        # CRYSTAL flags pseudopotential atoms as Z + 200 (e.g. "247" == Ag).
        if z > 200:
            z -= 200
        return atomic_number_to_symbol(z)

    lines = content.split('\n')
    in_geometry = False

    for line in lines:
        line = line.strip()

        # Detect start of geometry section
        if line.upper() in ['CRYSTAL', 'SLAB', 'POLYMER', 'MOLECULE']:
            in_geometry = True
            continue
        elif line.upper() in ['EXTERNAL', 'OPTGEOM', 'END', 'BASISSET']:
            # BASISSET ends the geometry for internal-basis decks (e.g. 3C methods
            # on MOLECULE/SLAB/POLYMER), which have NO 'END' between the atoms and
            # the basis block. Without it, in_geometry stayed True through the SCF
            # section and the TOLINTEG value line ("8 8 8 9 24") was parsed as a
            # spurious atom (Z=8 -> O; "9 9 9 11 38" -> Z=9 -> F on slabs).
            in_geometry = False
            continue

        if in_geometry and line and not line.startswith('#'):
            match = re.match(atom_pattern, line)
            if match:
                element = _symbol(int(match.group(1)))
                if element:
                    atoms.append(element)

    # Fallback: scan only the geometry block - from the CRYSTAL/SLAB/POLYMER/
    # MOLECULE record to the first END after it - so basis rows are never
    # mistaken for atoms. A deck with no geometry record (a properties .d3, an
    # EXTERNAL deck) has no atoms to give: its BAND/DOSS header lines
    # ("4 0 1000 1 37 1 0") read as an atomic number plus three coordinates,
    # which turned every .d3 into 'Be' or 'NeBO'.
    if not atoms:
        start = re.search(r'^[ \t]*(?:CRYSTAL|SLAB|POLYMER|MOLECULE)[ \t]*$',
                          content, re.MULTILINE | re.IGNORECASE)
        geometry_block = ''
        if start:
            geometry_block = re.split(r'\n\s*END\b', content[start.end():], maxsplit=1)[0]
        for atomic_num_str in re.findall(atom_pattern, geometry_block, re.MULTILINE):
            element = _symbol(int(atomic_num_str))
            if element:
                atoms.append(element)
    
    if not atoms:
        return None
    
    return _format_formula(Counter(atoms))


def _format_formula(atom_counts) -> str:
    """A formula from element counts. Convention: electropositive elements
    (cations/metals) first, ordered by atomic number, then the nonmetal anions
    in a fixed electronegativity order (so SiO2, TiPbO3, AgBr read naturally).
    mace.utils.formula's "mace" order."""
    return format_formula(atom_counts, "mace")


def extract_formula_from_cif(cif_file: Path) -> Optional[str]:
    """Extract chemical formula from a CIF file."""
    cif_file = Path(cif_file)  # accept str or Path
    if not cif_file.exists():
        return None
    
    try:
        with open(cif_file, 'r') as f:
            content = f.read()
    except:
        return None
    
    # Look for chemical formula in CIF
    formula_patterns = [
        r'_chemical_formula_sum\s+[\'"]([^\'"]+)[\'"]',
        r'_chemical_formula_sum\s+(\S+)',
        r'_chemical_formula_analytical\s+[\'"]([^\'"]+)[\'"]',
        r'_chemical_formula_analytical\s+(\S+)'
    ]
    
    for pattern in formula_patterns:
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            formula = match.group(1).strip()
            # Clean up formula (remove spaces, quotes)
            formula = re.sub(r'[\'"\s]', '', formula)
            return formula
    
    # If no formula found, count the sites of the atom-site loop: the
    # type-symbol column, else the label column ("Ti1" -> Ti). A regex on
    # the header line took the next loop tag ("_atom_site_fract_x") as the
    # element. Charges and site numbers are dropped ("O2-" -> O).
    symbols = _atom_site_symbols(content)
    if symbols:
        return _format_formula(Counter(symbols))

    return None


def _atom_site_symbols(content: str):
    """The element of each row of a CIF's ``_atom_site_`` loop, or []."""
    lines = content.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().lower() != 'loop_':
            i += 1
            continue
        tags = []
        j = i + 1
        while j < len(lines) and lines[j].strip().startswith('_'):
            tags.append(lines[j].strip().split()[0].lower())
            j += 1
        if not any(t.startswith('_atom_site_') and not t.startswith('_atom_site_aniso') for t in tags):
            i = j
            continue
        col = tags.index('_atom_site_type_symbol') if '_atom_site_type_symbol' in tags else (
            tags.index('_atom_site_label') if '_atom_site_label' in tags else None)
        if col is None:
            return []
        out = []
        while j < len(lines):
            row = lines[j].strip()
            if not row or row.startswith('#'):
                if out:
                    break
                j += 1
                continue
            if row.startswith('_') or row.lower().startswith(('loop_', 'data_')):
                break
            fields = row.split()
            if len(fields) > col:
                m = re.match(r"([A-Z][a-z]?)", fields[col].strip("'\""))
                if m and m.group(1) in _SYMBOL_SET:
                    out.append(m.group(1))
                elif m and m.group(1)[0] in _SYMBOL_SET:
                    out.append(m.group(1)[0])
            j += 1
        return out
    return []


_SYMBOL_SET = frozenset(_ELEMENT_SYMBOLS.values())


def extract_space_group_from_output(output_file: Path, content: Optional[str] = None) -> Optional[int]:
    """
    Extract space group number from CRYSTAL output file.
    
    Args:
        output_file: Path to .out file
        content: the file's text, when the caller has already read it
        
    Returns:
        Space group number (1-230) or None
    """
    output_file = Path(output_file)  # accept str or Path
    if not output_file.exists():
        return None
    
    if content is None:
        try:
            with open(output_file, 'r') as f:
                content = f.read()
        except:
            return None
    
    # First try to find explicit space group numbers
    number_patterns = [
        (r'SPACE GROUP NUMBER\s+(\d+)', ('space group number',)),
        (r'SPACE GROUP:\s+(\d+)', ('space group:',)),
        (r'S\.G\.\s+(\d+)', ('s.g.',)),
        (r'SYMMOPS - SPACE GROUP\s+(\d+)', ('symmops - space group',))
    ]
    
    for pattern, literals in number_patterns:
        match = ci_search(pattern, content, literals)
        if match:
            sg_num = int(match.group(1))
            if 1 <= sg_num <= 230:  # Valid space group range
                return sg_num
    
    # If no number found, try to map space group symbols to numbers
    symbol_pattern = r'SPACE GROUP.*:\s*([A-Z0-9\s/-]{1,20})'
    match = ci_search(symbol_pattern, content, ('space group', ':'))
    if match:
        sg_symbol = match.group(1).strip()
        # Take only the first line if there are line breaks
        sg_symbol = sg_symbol.split('\n')[0].strip()
        # Remove extra spaces and normalize
        sg_symbol = ' '.join(sg_symbol.split()).upper()
        return _space_group_symbol_to_number(sg_symbol)
    
    return None


def _space_group_symbol_to_number(symbol: str) -> Optional[int]:
    """Map space group symbol to number."""
    # Common space group mappings (Hermann-Mauguin symbols)
    symbol_to_number = {
        'P1': 1, 'P-1': 2, 'P2': 3, 'P21': 4, 'C2': 5, 'PM': 6, 'PC': 7, 'CM': 8, 'CC': 9,
        'P2/M': 10, 'P21/M': 11, 'C2/M': 12, 'P2/C': 13, 'P21/C': 14, 'C2/C': 15,
        'P222': 16, 'P2221': 17, 'P21212': 18, 'P212121': 19, 'C2221': 20, 'C222': 21, 'F222': 22,
        'I222': 23, 'I212121': 24, 'PMM2': 25, 'PMC21': 26, 'PCC2': 27, 'PMA2': 28, 'PCA21': 29,
        'PNC2': 30, 'PMN21': 31, 'PBA2': 32, 'PNA21': 33, 'PNN2': 34, 'CMM2': 35, 'CMC21': 36,
        'CCC2': 37, 'AMM2': 38, 'AEM2': 39, 'AMA2': 40, 'AEA2': 41, 'FMM2': 42, 'FDD2': 43,
        'IMM2': 44, 'IBA2': 45, 'IMA2': 46, 'PMMM': 47, 'PNNN': 48, 'PCCM': 49, 'PBAN': 50,
        'PMMA': 51, 'PNNA': 52, 'PMNA': 53, 'PCCA': 54, 'PBAM': 55, 'PCCN': 56, 'PBCM': 57,
        'PNNM': 58, 'PMMN': 59, 'PBCN': 60, 'PBCA': 61, 'PNMA': 62, 'CMCM': 63, 'CMCE': 64,
        'CMCA': 64,  # the pre-2002 symbol of Cmce, which CRYSTAL23 prints
        'CMMM': 65, 'CCCM': 66, 'CMME': 67, 'CCCE': 68, 'FMMM': 69, 'FDDD': 70, 'IMMM': 71,
        'IBAM': 72, 'IBCA': 73, 'IMMA': 74, 'P4': 75, 'P41': 76, 'P42': 77, 'P43': 78,
        'I4': 79, 'I41': 80, 'P-4': 81, 'I-4': 82, 'P4/M': 83, 'P42/M': 84, 'P4/N': 85,
        'P42/N': 86, 'I4/M': 87, 'I41/A': 88, 'P422': 89, 'P4212': 90, 'P4122': 91,
        'P41212': 92, 'P4222': 93, 'P42212': 94, 'P4322': 95, 'P43212': 96, 'I422': 97,
        'I4122': 98, 'P4MM': 99, 'P4BM': 100, 'P42CM': 101, 'P42NM': 102, 'P4CC': 103,
        'P4NC': 104, 'P42MC': 105, 'P42BC': 106, 'I4MM': 107, 'I4CM': 108, 'I41MD': 109,
        'I41CD': 110, 'P-42M': 111, 'P-42C': 112, 'P-421M': 113, 'P-421C': 114, 'P-4M2': 115,
        'P-4C2': 116, 'P-4B2': 117, 'P-4N2': 118, 'I-4M2': 119, 'I-4C2': 120, 'I-42M': 121,
        'I-42D': 122, 'P4/MMM': 123, 'P4/MCC': 124, 'P4/NBM': 125, 'P4/NNC': 126, 'P4/MBM': 127,
        'P4/MNC': 128, 'P4/NMM': 129, 'P4/NCC': 130, 'P42/MMC': 131, 'P42/MCM': 132, 'P42/NBC': 133,
        'P42/NNM': 134, 'P42/MBC': 135, 'P42/MNM': 136, 'P42/NMC': 137, 'P42/NCM': 138, 'I4/MMM': 139,
        'I4/MCM': 140, 'I41/AMD': 141, 'I41/ACD': 142, 'P3': 143, 'P31': 144, 'P32': 145,
        'R3': 146, 'P-3': 147, 'R-3': 148, 'P312': 149, 'P321': 150, 'P3112': 151,
        'P3121': 152, 'P3212': 153, 'P3221': 154, 'R32': 155, 'P3M1': 156, 'P31M': 157,
        'P3C1': 158, 'P31C': 159, 'R3M': 160, 'R3C': 161, 'P-31M': 162, 'P-31C': 163,
        'P-3M1': 164, 'P-3C1': 165, 'R-3M': 166, 'R-3C': 167, 'P6': 168, 'P61': 169,
        'P65': 170, 'P62': 171, 'P64': 172, 'P63': 173, 'P-6': 174, 'P6/M': 175,
        'P63/M': 176, 'P622': 177, 'P6122': 178, 'P6522': 179, 'P6222': 180, 'P6422': 181,
        'P6322': 182, 'P6MM': 183, 'P6CC': 184, 'P63CM': 185, 'P63MC': 186, 'P-6M2': 187,
        'P-6C2': 188, 'P-62M': 189, 'P-62C': 190, 'P6/MMM': 191, 'P6/MCC': 192, 'P63/MCM': 193,
        'P63/MMC': 194, 'P23': 195, 'F23': 196, 'I23': 197, 'P213': 198, 'I213': 199,
        'PM-3': 200, 'PN-3': 201, 'FM-3': 202, 'FD-3': 203, 'IM-3': 204, 'PA-3': 205,
        'IA-3': 206, 'P432': 207, 'P4232': 208, 'F432': 209, 'F4132': 210, 'I432': 211,
        'P4332': 212, 'P4132': 213, 'I4132': 214, 'P-43M': 215, 'F-43M': 216, 'I-43M': 217,
        'P-43N': 218, 'F-43C': 219, 'I-43D': 220, 'PM-3M': 221, 'PN-3N': 222, 'PM-3N': 223,
        'PN-3M': 224, 'FM-3M': 225, 'FM-3C': 226, 'FD-3M': 227, 'FD-3C': 228, 'IM-3M': 229, 'IA-3D': 230
    }
    
    # Try different variations of the symbol
    variations = [
        symbol,  # Original with spaces
        symbol.replace(' ', ''),  # No spaces: "FD3M"
        symbol.replace(' ', '-'),  # All spaces to dashes: "F-D-3-M"
        symbol.replace(' ', '/'),  # Spaces to slashes: "F/D/3/M"
        re.sub(r'(\d)', r'-\1', symbol.replace(' ', '')),  # Insert dash before numbers: "FD-3M"
        re.sub(r'(\d)', r'/\1', symbol.replace(' ', '')),  # Insert slash before numbers: "FD/3M"
    ]
    
    for var in variations:
        if var in symbol_to_number:
            return symbol_to_number[var]
    
    return None


def extract_material_info_from_files(d12_file: Path = None, 
                                    cif_file: Path = None, 
                                    output_file: Path = None) -> Tuple[Optional[str], Optional[int]]:
    """
    Extract formula and space group from available files.
    
    Args:
        d12_file: D12 input file
        cif_file: CIF file  
        output_file: CRYSTAL output file
        
    Returns:
        Tuple of (formula, space_group_number)
    """
    formula = None
    space_group = None

    # Accept str or Path for any provided file (callers pass plain strings).
    d12_file = Path(d12_file) if d12_file else None
    cif_file = Path(cif_file) if cif_file else None
    output_file = Path(output_file) if output_file else None

    # The cell the output prints, else the deck expanded by its space group
    # (material_info); the deck's own atom lines are the asymmetric unit only
    # (TiPbO3 read as TiPbO2), so they come after both.
    info = material_info(output_file=output_file, d12_file=d12_file)
    if info.get("source") in ("output", "d12"):
        formula = info["formula"]

    # Try to get formula from multiple sources
    if not formula and d12_file and d12_file.exists():
        formula = deck_formula(d12_file)
    
    if not formula and cif_file and cif_file.exists():
        formula = extract_formula_from_cif(cif_file)
    
    # Get space group from output file
    if output_file and output_file.exists():
        space_group = extract_space_group_from_output(output_file)
    
    return formula, space_group


_DIM_NAMES = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}


def _formulas(numbers, molecule: bool) -> Optional[Tuple[str, str]]:
    """(formula, cell formula) from the atomic numbers of a whole cell: the
    formula is reduced by the counts' greatest common divisor, except for a
    molecule (H2O2 is not HO)."""
    from math import gcd
    from functools import reduce
    counts = Counter()
    for z in numbers:
        sym = atomic_number_to_symbol(int(z) % 100)    # CRYSTAL: Z + 200 for an ECP atom
        if sym:
            counts[sym] += 1
    if not counts:
        return None
    cell = _format_formula(counts)
    if molecule:
        return cell, cell
    g = reduce(gcd, counts.values())
    return _format_formula(Counter({k: v // g for k, v in counts.items()})), cell


def output_dimensionality(output_file) -> Optional[str]:
    """The stored word for the system of an output (MOLECULE, POLYMER, SLAB,
    CRYSTAL) as the one reader reads it (mace/codes/crystal/dimensionality.py:
    the DIMENSIONALITY line, a properties run's primitive cell, the banner);
    None when the output shows none (a run that stopped first)."""
    from mace.codes.crystal.dimensionality import of_output
    from mace.core.dimensionality import DIM_LABELS
    return DIM_LABELS.get(of_output(output_file)[0])


def _info_from_output(output_file: Path, missing: Optional[list] = None) -> Optional[Dict]:
    """Formula, cell formula and dimensionality from the last geometry the
    output prints, read with the GUI's structure reader (so the database and
    the structure view agree); None when it prints no geometry, or when the
    reader cannot run (its ImportError, e.g. no ASE, appended to ``missing``)."""
    try:
        from mace.gui.structures import read_out_frames
        data = read_out_frames(Path(output_file))
    except ImportError as e:
        if missing is not None:
            missing.append(str(e))
        return None
    except Exception:
        return None
    if not data.get("frames"):
        return None
    dim = data.get("dimensionality")
    f = _formulas(data["frames"][-1]["structure"]["numbers"], molecule=(dim == "MOLECULE"))
    if not f:
        return None
    return {"formula": f[0], "cell_formula": f[1], "dimensionality": dim, "source": "output"}


def _info_from_d12(d12_file: Path) -> Optional[Dict]:
    """A 3D deck's asymmetric unit expanded by its space group (the GUI's
    d12_atoms): the reduced formula and the formula of the conventional cell;
    a group-1 SLAB, POLYMER or MOLECULE deck's atoms as listed, a MOLECULE or
    POLYMER deck in a point or rod group expanded to every atom, its
    dimensionality from their periodic axes (a molecule's whole formula).
    None for a deck that cannot be expanded (a SLAB deck in a layer group other than 1)."""
    try:
        from mace.gui.structures import d12_atoms
        atoms, _sg = d12_atoms(Path(d12_file))
    except Exception:
        return None
    pbc = [bool(x) for x in atoms.pbc]
    f = _formulas(atoms.numbers, molecule=not any(pbc))
    if not f:
        return None
    return {"formula": f[0], "cell_formula": f[1], "dimensionality": _DIM_NAMES[sum(pbc)], "source": "d12"}


def material_info(output_file: Path = None, d12_file: Path = None) -> Dict:
    """What the materials table records about a material, from its output
    first: ``formula`` (reduced; a molecule's whole formula), ``cell_formula``
    (the cell CRYSTAL computed, or the deck's conventional cell),
    ``dimensionality`` and ``source`` ("output" or "d12"). A deck is the
    fallback when the output prints no geometry (BAND, DOSS, a run that
    stopped early). Keys are None when neither file gives them; then
    ``missing`` names a reader the output's geometry needed and this install
    lacks (its ImportError's text), else it is None."""
    info: Dict = {"formula": None, "cell_formula": None, "dimensionality": None, "source": None}
    out = Path(output_file) if output_file else None
    missing: list = []
    if out is not None and out.is_file():
        got = _info_from_output(out, missing)
        if got:
            return got
        info["dimensionality"] = output_dimensionality(out)
    if d12_file and Path(d12_file).is_file():
        got = _info_from_d12(Path(d12_file))
        if got:
            if info["dimensionality"] not in (None, "CRYSTAL"):
                got["dimensionality"] = info["dimensionality"]
            return got
    info["missing"] = missing[0] if missing else None
    return info


_GEOMETRY_WORDS = ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE")

#: keywords that change the geometry after the atom lines: the deck's own atoms are then not its cell
_GEOMETRY_EDITS = frozenset(("ATOMINSE", "ATOMREMO", "ATOMSUBS", "ATOMDISP", "ATOMROT", "SUPERCEL", "SUPERCON",
                             "SCELCONF", "SLABCUT", "NANOTUBE", "CLUSTER", "ROTCRY", "ATOMSYMM", "MODISYMM",
                             "BREAKSYM"))
#: the group each geometry keyword's group line names
_GROUP_KINDS = {"CRYSTAL": "space", "SLAB": "layer", "POLYMER": "rod", "MOLECULE": "point"}
#: the decks deck_formula's note has named in this process (by path): it is said once per deck
_FORMULA_NOTED = set()
_ATOM_LINE = re.compile(r'^\s*(\d+)\s+' + r'\s+'.join([r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?'] * 3))


def _counted_atoms(d12_file: Path):
    """(geometry keyword, group number, atomic numbers) of a deck as it lists its atoms: the atom lines its own
    count gives (the line after the cell parameters, or after the group line of a MOLECULE deck). The atomic
    numbers are None when the count or its atom lines cannot be read, or when a geometry-editing keyword follows
    the atoms before END."""
    try:
        lines = [ln.strip() for ln in Path(d12_file).read_text(errors="replace").split("\n")]
    except OSError:
        return None, None, None
    start = next((i for i, ln in enumerate(lines) if ln.upper() in _GEOMETRY_WORDS), None)
    if start is None:
        return None, None, None
    keyword = lines[start].upper()
    at = start + 2 if keyword == "CRYSTAL" else start + 1      # a CRYSTAL deck's IFLAG IFHR IFSO line comes first
    try:
        group = int(lines[at].split()[0])
    except (IndexError, ValueError):
        return keyword, None, None
    if keyword == "CRYSTAL":
        flags = lines[start + 1].split()
        if len(flags) > 2 and flags[2].isdigit() and int(flags[2]) > 1:
            at += 1                                              # IFSO > 1: the origin shift has its own line
    at += 1 if keyword == "MOLECULE" else 2
    if at >= len(lines) or not re.fullmatch(r'\d+', lines[at]):
        return keyword, group, None
    n = int(lines[at])
    rows = [_ATOM_LINE.match(ln) for ln in lines[at + 1:at + 1 + n]]
    if not n or len(rows) != n or not all(rows):
        return keyword, group, None
    for ln in lines[at + 1 + n:]:
        if ln.upper() in ("END", "BASISSET"):
            break
        if ln.upper() in _GEOMETRY_EDITS:
            return keyword, group, None
    return keyword, group, [int(m.group(1)) for m in rows]


def _formula_note(d12_file: Path, keyword: str, group: int) -> None:
    """The note of a deck whose formula is read from its unique atoms (a group other than 1): on stderr, once per
    deck path in this process."""
    key = str(Path(d12_file).resolve())
    if key in _FORMULA_NOTED:
        return
    _FORMULA_NOTED.add(key)
    kind = _GROUP_KINDS.get(keyword, "space")
    try:
        import ase  # noqa: F401
        text = f"the formula of a deck in {kind} group {group} is read from its unique atoms and can be wrong"
    except ImportError:
        text = (f"the formula needs ase to read a deck in {kind} group {group}; read from its unique atoms it can be "
                "wrong: pip install ase (or conda install -c conda-forge ase)")
    print(f"{Path(d12_file).name}: {text}", file=sys.stderr)


def deck_formula(d12_file, certain: bool = False) -> Optional[str]:
    """The formula a deck's material is registered with: ``material_info``'s when it reads the deck (with ase:
    the deck expanded by its group); else the deck's own atom lines, by its own count, where they give the
    formula for certain: every atom of a group-1 deck (reduced as material_info reduces it, a molecule whole),
    or the one element of a deck in another group. Anywhere else (the count unread, a geometry-editing keyword
    after the atoms, two or more elements in a group other than 1) it is what extract_formula_from_d12 gives,
    unchanged, and a deck in a group other than 1 says once that its formula can be wrong. ``certain``: None
    there instead, for a caller that keeps a fallback of its own."""
    d12_file = Path(d12_file)
    if d12_file.is_file():
        formula = material_info(d12_file=d12_file).get("formula")
        if formula:
            return formula
    keyword, group, numbers = _counted_atoms(d12_file)
    if numbers is not None:
        if group == 1:
            got = _formulas(numbers, molecule=(keyword == "MOLECULE"))
            if got:
                return got[0]
        else:
            symbols = {atomic_number_to_symbol(int(z) % 100) for z in numbers}
            if len(symbols) == 1 and None not in symbols:
                return symbols.pop()
    if group not in (None, 1) and not certain:
        _formula_note(d12_file, keyword, group)
    return None if certain else extract_formula_from_d12(d12_file)


def registration_info(d12_file) -> Dict:
    """What a CRYSTAL run's material is registered with before the run has an output (``mace run --track``,
    ``mace submit --track``, the queue): the folder build's reading of the deck (``material_info``: the deck
    expanded by its group, the formula reduced and the cell's kept apart as ``cell_formula``, and its
    dimensionality), else the deck's atom lines and its geometry keyword (a SLAB deck in a layer group other
    than 1), and "Unknown" without either. So a run that fails stores the formula and dimensionality a folder
    build of its output stores."""
    d12_file = Path(d12_file)
    info = material_info(d12_file=d12_file) if d12_file.is_file() else {}
    formula = info.get("formula") or deck_formula(d12_file)
    dim = info.get("dimensionality")
    if dim is None and d12_file.is_file():
        try:
            lines = [ln.strip().upper() for ln in d12_file.read_text(errors="replace").splitlines()[1:8]]
        except OSError:
            lines = []
        dim = next((w for w in lines if w in _GEOMETRY_WORDS), None)
    # "Unknown" when the deck gives none (a .d3), as the queue's deck reader stored (materials.formula is NOT NULL)
    return {"formula": formula or "Unknown", "cell_formula": info.get("cell_formula"), "dimensionality": dim}


def code_material(counts: Dict[str, int], periodicity) -> Dict:
    """What another code's run (Quantum ESPRESSO, LAMMPS) registers its material with, on every route (``mace run
    --track``, the queue, the folder build, a recorded failure): ``formula`` in Hill order (C, H, then
    alphabetical), reduced by the counts' greatest common divisor except for a molecule (H2O2 is not HO), as
    material_info reduces a CRYSTAL cell; ``cell_formula``, the input cell's counts (Z kept apart); and
    ``dimensionality``, the stored word of the run's declared ``periodicity`` (None when it declares none)."""
    from math import gcd
    from functools import reduce
    from mace.core.dimensionality import DIM_LABELS

    def hill(c):
        first = [e for e in ("C", "H") if e in c] if "C" in c else []
        order = first + sorted(e for e in c if e not in first)
        return "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in order)

    counts = {el: int(n) for el, n in counts.items() if n}
    if not counts:
        return {"formula": None, "cell_formula": None, "dimensionality": DIM_LABELS.get(periodicity)}
    g = 1 if periodicity == 0 else reduce(gcd, counts.values())
    return {"formula": hill({el: n // g for el, n in counts.items()}), "cell_formula": hill(counts),
            "dimensionality": DIM_LABELS.get(periodicity)}


def atomic_number_to_symbol(atomic_num: int) -> Optional[str]:
    """Convert atomic number to element symbol."""
    return _ELEMENT_SYMBOLS.get(atomic_num)


def _updates_formula_as_opt_deck(d12_file: Path, content: str) -> bool:
    """True for an OPT .d12 deck (an OPTGEOM record) that is not a property deck.

    Keywords are whole-line records with the title left out: MACE titles decks
    after the file name, so an SP named "..._BULK_OPTGEOM_..." would otherwise
    count as an OPT, and a title holding "BAND" or "DOSS" as a property deck.
    """
    records = deck_records_for(d12_file, content)
    is_opt_calc = 'OPTGEOM' in records and d12_file.suffix == '.d12'
    is_property_calc = d12_file.suffix == '.d3' or 'BAND' in records or 'DOSS' in records
    return is_opt_calc and not is_property_calc


def update_materials_table_info(db, material_id: str, d12_file: Path = None, 
                               cif_file: Path = None, output_file: Path = None):
    """
    Update materials table with extracted formula and space group.
    
    Args:
        db: MaterialDatabase instance
        material_id: Material ID to update
        d12_file: D12 input file
        cif_file: Original CIF file
        output_file: CRYSTAL output file
    """
    formula, space_group = extract_material_info_from_files(d12_file, cif_file, output_file)
    
    # Check if material already has a formula - only update if empty or this is an OPT calculation
    existing_material = None
    try:
        with db._get_connection() as conn:
            cursor = conn.execute("SELECT formula, space_group, dimensionality FROM materials WHERE material_id = ?",
                                  (material_id,))
            result = cursor.fetchone()
            if result:
                existing_material = {'formula': result[0], 'space_group': result[1], 'dimensionality': result[2]}
    except Exception:
        pass
    # a space group only for a 3D material (the output's word first, else the stored one): a slab, chain or
    # molecule keeps none, as the folder build stores it
    dimensionality = None
    if output_file and Path(output_file).is_file():
        try:
            dimensionality = output_dimensionality(output_file)
        except Exception:
            dimensionality = None
    if (dimensionality or (existing_material or {}).get('dimensionality') or 'CRYSTAL') != 'CRYSTAL':
        space_group = None

    # Only update formula if:
    # 1. No existing formula (or the 'Unknown' placeholder), OR
    # 2. This is an OPT d12 file (not SP/BAND/DOSS)
    should_update_formula = False
    if formula:
        if (not existing_material or not existing_material.get('formula')
                or existing_material['formula'] == 'Unknown'):
            should_update_formula = True
        elif d12_file and d12_file.exists():
            # Check if this is an OPT calculation (contains OPTGEOM) and not a property calculation
            try:
                with open(d12_file, 'r') as f:
                    content = f.read()

                # An OPT replaces the formula (its geometry is the one that
                # stands). A short formula is no sign of a wrong one: Si, C2 and
                # Cu are real, and replacing them let any later deck overwrite.
                if _updates_formula_as_opt_deck(d12_file, content):
                    should_update_formula = True
            except Exception:
                pass
    
    if (should_update_formula and formula) or space_group:
        try:
            with db._get_connection() as conn:
                update_fields = []
                update_values = []
                
                if should_update_formula and formula:
                    update_fields.append('formula = ?')
                    update_values.append(formula)
                
                if space_group:
                    update_fields.append('space_group = ?')
                    update_values.append(space_group)
                
                if update_fields:
                    update_fields.append('updated_at = ?')
                    update_values.append(datetime.now().isoformat())
                    update_values.append(material_id)
                    
                    query = f"UPDATE materials SET {', '.join(update_fields)} WHERE material_id = ?"
                    conn.execute(query, update_values)
                    
                    updated_formula = formula if should_update_formula else existing_material.get('formula', 'unchanged')
                    print(f"  📝 Updated material {material_id}: formula={updated_formula}, space_group={space_group}")
                    
        except Exception as e:
            print(f"  ⚠️  Error updating material {material_id}: {e}")


if __name__ == "__main__":
    # Test the extractor
    import sys
    if len(sys.argv) > 1:
        test_file = Path(sys.argv[1])
        if test_file.suffix == '.d12':
            formula = extract_formula_from_d12(test_file)
            print(f"Formula from {test_file}: {formula}")
        elif test_file.suffix == '.out':
            space_group = extract_space_group_from_output(test_file)
            print(f"Space group from {test_file}: {space_group}")
        elif test_file.suffix == '.cif':
            formula = extract_formula_from_cif(test_file)
            print(f"Formula from {test_file}: {formula}")
    else:
        print("Usage: python formula_extractor.py <file.d12|file.out|file.cif>")