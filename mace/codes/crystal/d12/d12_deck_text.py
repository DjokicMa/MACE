"""
Deck-text constants and helpers for the CRYSTAL d12 parsers
-----------------------------------------------------------
The module-level names d12_parsers.py has always held: the CRYSTAL
dimensionality reader and Fortran number tokens (mace/codes/crystal/), the
dimensionality words, the low-dimensional group records, the deck keys
opt2d12 never merges, rotation_matrix_to_xyz and the exchange-correlation
keyword maps. Moved here unchanged; d12_parsers re-exports every name.
"""

from typing import List

# The one CRYSTAL dimensionality reader and CRYSTAL's Fortran number tokens
# (mace/codes/crystal/; no copy exists).
from mace.codes.crystal import dimensionality as _dimensionality
from mace.codes.crystal import numbers as _numbers

# CrystalOutputParser's "dimensionality" words for the reader's 3, 2, 1, 0
# (mace.core is not importable by path, so the words are written here).
DIM_WORDS = {3: "CRYSTAL", 2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}

# The group record a SLAB / POLYMER / MOLECULE deck carries, and its range
# (CRYSTAL23 manual Appendix A.2: 80 layer groups; A.3: 99 rod groups; A.4: 47
# point groups). The record is never a 3D space group number: CRYSTAL stops
# with "SLAB GROUP NUMBER OUT OF RANGE" on one above the range, and reads one
# inside it as a different group.
LOW_DIM_GROUPS = {"SLAB": ("layer_group", 80), "POLYMER": ("rod_group", 99),
                  "MOLECULE": ("point_group", 47)}

# CrystalInputParser keys describing the parent deck's own geometry input. A
# derived deck takes its geometry from the .out (the optimized structure), so
# opt2d12 never merges these into its settings. ``origin_shift`` is not one of
# them: it is the record IFSO > 1 in ``origin_setting`` requires, and the
# child keeps the parent's origin setting (CRYSTAL prints the atoms in the
# frame of the deck's own origin, so the .out's coordinates go with it).
DECK_GEOMETRY_KEYS = (
    "cell_record", "cell_parameters", "n_atoms", "atoms",
    "atom_coordinate_text", "atom_labels",
    "point_group", "rhombohedral_axes", "geometry_unparsed",
)

# CrystalInputParser keys about the deck's own records rather than settings:
# records exactly as the deck spells them, for writing the same deck back, and
# the FREQCALC records it could not read. opt2d12 never merges these either: a
# derived deck carries the normalized forms ("external_basis_data"), as it
# always has.
DECK_TEXT_KEYS = ("title", "external_basis_text", "freq_unparsed")


def rotation_matrix_to_xyz(rotation: List[List[float]], translation: List[float]) -> str:
    """
    Convert a rotation matrix and translation vector to xyz notation.

    Args:
        rotation: 3x3 rotation matrix [[r11,r12,r13],[r21,r22,r23],[r31,r32,r33]]
        translation: Translation vector [tx, ty, tz] in fractional coordinates

    Returns:
        String in xyz notation, e.g., '-x+1/2, -y, z+1/2'
    """
    axes = ['x', 'y', 'z']
    result = []

    for i in range(3):  # For each output coordinate (x', y', z')
        terms = []

        # Rotation part
        for j in range(3):  # For each input coordinate (x, y, z)
            coeff = rotation[i][j]

            # Round to handle floating point errors
            coeff = round(coeff)

            if coeff == 0:
                continue
            elif coeff == 1:
                terms.append(axes[j])
            elif coeff == -1:
                terms.append(f'-{axes[j]}')
            else:
                # Handle other integer coefficients (rare but possible)
                if coeff > 0:
                    terms.append(f'{int(coeff)}*{axes[j]}')
                else:
                    terms.append(f'{int(coeff)}*{axes[j]}')

        # Translation part - convert to fraction string
        trans = translation[i]

        # Handle common fractional translations
        # Normalize to [0, 1) range
        trans = trans % 1.0
        if trans < 0:
            trans += 1.0

        # Round to handle floating point errors and identify common fractions
        trans = round(trans, 4)

        trans_str = ""
        if abs(trans) > 0.001:  # Non-zero translation
            # Common fractional values
            if abs(trans - 0.5) < 0.01:
                trans_str = "+1/2"
            elif abs(trans - 0.25) < 0.01:
                trans_str = "+1/4"
            elif abs(trans - 0.75) < 0.01:
                trans_str = "+3/4"
            elif abs(trans - 1.0/3.0) < 0.01:
                trans_str = "+1/3"
            elif abs(trans - 2.0/3.0) < 0.01:
                trans_str = "+2/3"
            elif abs(trans - 1.0/6.0) < 0.01:
                trans_str = "+1/6"
            elif abs(trans - 5.0/6.0) < 0.01:
                trans_str = "+5/6"
            else:
                # Use decimal for unusual translations
                trans_str = f"+{trans:.4f}"

        # Combine terms
        if terms:
            coord_str = terms[0]
            for t in terms[1:]:
                if t.startswith('-'):
                    coord_str += t
                else:
                    coord_str += '+' + t
            coord_str += trans_str
        else:
            # No rotation component, just translation
            if trans_str:
                coord_str = trans_str.lstrip('+')  # Remove leading + for pure translations
            else:
                coord_str = '0'

        result.append(coord_str)

    return ', '.join(result)


# What the writer emits -> the single functional name the rest of MACE uses.
# Without these a generated deck cannot be read back: the writer has always
# emitted the standalone exchange+correlation keyword for PBESOL/SOGGA, and now
# emits an EXCHANGE/CORRELAT pair for the functionals CRYSTAL has no standalone
# keyword for. Keep in step with d12_writer.functional_keyword_map and
# d12_writer.EXCHANGE_CORRELATION_PAIRS.
# PBEXC is not here: the writer writes MACE's "PBE" as the bare keyword PBE
# (which CRYSTAL23 accepts as the same functional), so a parent's PBEXC is
# kept as PBEXC, the keyword it wrote.
STANDALONE_XC_TO_FUNCTIONAL = {
    "PBESOLXC": "PBESOL",
    "SOGGAXC": "SOGGA",
}

XC_PAIR_TO_FUNCTIONAL = {
    ("VBH", "VBH"): "VBH",
    ("PWGGA", "PWGGA"): "PWGGA",
    ("WCGGA", "PWGGA"): "WCGGA",
}
