"""Element symbols from CIF atom-site symbols and labels, whatever their case.

ase.io.cif takes the element from ``_atom_site_type_symbol`` (or, when that
column is missing, ``_atom_site_label``) with ``re.search("[A-Z][a-z]?")``.
That reads an all-caps "BI" as boron, "CL" as carbon and "SN3+" as sulfur, and
it fails outright on a lower-case "bi". MACE reads CIFs through
:func:`read_cif` (and :func:`normalize_block` for code that walks
``ase.io.cif.parse_cif`` blocks itself), which hands ase a symbol it reads
correctly and otherwise leaves ase's reading untouched. POSCAR species
lines get the same treatment from :func:`normalize_poscar_species`.

The rule (:func:`element_symbol`):

* Take the first run of letters in the token: "BI1" -> "BI", "Bi3+" -> "Bi",
  "O2-" -> "O", "Bi1a" -> "Bi".
* If its first two letters, capitalized ("BI" -> "Bi", "bi" -> "Bi"), are an
  element, that is the element. Only when they are not does the first letter
  alone name it ("Ow" -> "O", "HA1" -> "H", "B2" -> "B").
* "D" (deuterium) is kept as "D", which ase reads as H with the deuterium mass.

``_atom_site_type_symbol`` holds only the element and an optional charge, so
the rule is unambiguous there. A label without a type symbol can be
genuinely ambiguous in capitals: "CO1" may be cobalt or a carbon named "CO1",
"CA1" calcium or an alpha carbon. The two-letter element wins, as it does for
"BI1". A CIF that means otherwise should carry ``_atom_site_type_symbol``,
which is always preferred over the label.
"""

import os
import re
from typing import List, Optional

_ASE_PICK = re.compile(r"[A-Z][a-z]?")          # what ase.io.cif matches
_LETTERS = re.compile(r"[A-Za-z]+")


def _valid() -> frozenset:
    from ase.data import chemical_symbols
    return frozenset(chemical_symbols[1:]) | {"D"}


def element_symbol(token) -> Optional[str]:
    """The element a CIF type symbol or label names, properly capitalized, or
    None when no element can be read from it. See the module docstring."""
    m = _LETTERS.search(str(token))
    if not m:
        return None
    letters = m.group(0)
    valid = _valid()
    two = letters[:2].capitalize()
    if len(two) == 2 and two in valid:
        return two
    one = letters[0].upper()
    return one if one in valid else None


def _ase_pick(token: str) -> Optional[str]:
    m = _ASE_PICK.search(str(token))
    return m.group(0) if m else None


def _fixed_column(values) -> Optional[List[str]]:
    """``values`` with each entry replaced by its element wherever ase would
    read a different one (or none); None when ase already reads them all."""
    out, changed = [], False
    for v in values:
        el = element_symbol(v)
        if el is not None and el != _ase_pick(v):
            out.append(el)
            changed = True
        else:
            out.append(v)
    return out if changed else None


def _normalize_symbols(block):
    """An ase CIFBlock whose atom-site symbols ase reads as the right elements.

    The same block is returned when nothing needs changing. Otherwise a copy
    with ``_atom_site_type_symbol`` corrected; when the CIF has only labels,
    the copy gets a ``_atom_site_type_symbol`` column made from them, so the
    labels themselves stay as written."""
    from ase.io.cif import CIFBlock
    try:
        types = block.get("_atom_site_type_symbol")
        labels = block.get("_atom_site_label")
    except Exception:
        return block
    if isinstance(types, list):
        fixed = _fixed_column(types)
    elif types is None and isinstance(labels, list):
        fixed = _fixed_column(labels)
    else:
        return block
    if fixed is None:
        return block
    tags = dict(block.items())
    tags["_atom_site_type_symbol"] = fixed
    return CIFBlock(block.name, tags)


def normalize_block(block, setting=None):
    """An ase CIFBlock that ase reads as the structure the file describes: the atom-site symbols as
    the right elements (:func:`_normalize_symbols`), and a block without symmetry operators expanded
    in the setting it names instead of the standard one of its number (:func:`_with_setting`). The
    same block is returned when nothing needs changing. Raises
    :class:`mace.utils.setting.SettingUnclear` (a ValueError) when the setting cannot be told."""
    return _with_setting(_normalize_symbols(block), setting)


_NOTES = []
_XYZ_TAG = "_symmetry_equiv_pos_as_xyz"


def notes():
    """The lines the reader has for the user since the last call (which setting a file without
    operators was read in), oldest first. Each was also said once through ``folder_settings.note``."""
    out = list(_NOTES)
    del _NOTES[:]
    return out


def _say(line):
    _NOTES.append(line)
    try:
        from mace.utils import folder_settings
        folder_settings.note(line)
    except (OSError, ValueError):       # stderr closed, broken or unable to encode the line; notes() still has it
        pass


def _operator_tags(block):
    """The block's tags that hold symmetry operators of any kind (the magnetic ones included)."""
    return [k for k in block.keys() if "symop" in k or "equiv_pos" in k]


def _only_identity(block, op_tags):
    """True when the block's ordinary operator loop holds nothing but x,y,z."""
    ops = []
    for tag in op_tags:
        if tag.endswith("xyz") and "magn" not in tag:
            value = block.get(tag)
            ops += value if isinstance(value, list) else [value]
    return bool(ops) and all("".join(str(o).split()).lower().strip("'\"") == "x,y,z" for o in ops) \
        and not any("magn" in tag for tag in op_tags)


def _records(block):
    """(element symbols, fractional positions) of the block's atom-site loop, or None."""
    try:
        cols = [block.get("_atom_site_fract_" + k) for k in "xyz"]
        names = block.get("_atom_site_type_symbol") or block.get("_atom_site_label")
        if not all(isinstance(c, list) for c in cols) or not isinstance(names, list):
            return None
        symbols = [element_symbol(n) for n in names]
        if None in symbols:
            return None
        return ["H" if s == "D" else s for s in symbols], [[float(c[i]) for c in cols] for i in range(len(names))]
    except ValueError:                  # a coordinate that is no number ("?", "."): ase reports it when it reads the block
        return None


def _with_setting(block, setting=None):
    """``block`` with the operators of the setting it is in, when it names a space group above 1 and
    lists no symmetry operators of any kind (a magnetic CIF's loops count: such a block is returned as
    it is). The setting is read by :func:`mace.utils.setting.block_setting`; a non-standard one becomes
    the block's operator loop, so ase expands the atoms by it. A block whose loop holds only x,y,z
    while it names a group is read as :func:`mace.utils.setting.identity_loop_reading` decides.
    ``setting`` names the setting instead of the file. Without spglib nothing is checked, and a symbol
    that is not the standard one of its number gets a warning line."""
    from ase.io.cif import CIFBlock
    try:
        from mace.utils import setting as _setting
        number = _setting.block_number(block)
        op_tags = _operator_tags(block)
        cellpar = [float(block.get(k)) for k in ("_cell_length_a", "_cell_length_b", "_cell_length_c",
                                                 "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma")]
    except (TypeError, ValueError):     # a cell parameter missing (None) or no number: nothing to read a setting from
        return block
    if number is None or number == 1:
        return block
    identity = bool(op_tags) and _only_identity(block, op_tags)
    if op_tags and not identity:
        if setting is not None:
            raise _setting.SettingUnclear(_setting.LISTS_OPERATORS)
        return _exact(block) if _center_off_origin(block, op_tags, number) else block
    records = _records(block)
    if records is None:
        return block
    try:
        import spglib  # noqa: F401
    except ImportError:
        _unchecked(block, number)
        return block
    if identity and setting is None:
        hall, line = _setting.identity_loop_reading(block, cellpar, records)
    else:
        reading = _setting.block_setting(block, cellpar, records, forced=setting)
        hall, line = reading.hall, reading.line
    if line:
        _say(line)
    if hall is None:
        return block
    if hall == 0:                   # the listed atoms and nothing else: no inversion added by ase's table
        return _exact(block)
    tags = {k: v for k, v in block.items() if k not in op_tags}
    tags[_XYZ_TAG] = [_setting.xyz_text(r, t) for r, t in _setting.operators(hall)]
    return _exact(CIFBlock(block.name, tags))


def _center_off_origin(block, op_tags, number):
    """True when the listed operators hold inversions and none of them has its center on the origin,
    while ase's table for the number is centrosymmetric: ase then adds -x,-y,-z to every listed operator (it keeps
    the table's inversion at the origin), which doubles the atoms of such a file."""
    try:
        from ase.spacegroup import Spacegroup
        from ase.spacegroup.spacegroup import parse_sitesym
        if not Spacegroup(number, 1).centrosymmetric:
            return False
        ops = []
        for tag in op_tags:
            if tag.endswith("xyz") and "magn" not in tag:
                value = block.get(tag)
                ops += value if isinstance(value, list) else [value]
        rot, tra = parse_sitesym([str(o) for o in ops])
        centers = [any(abs((v + 0.5) % 1.0 - 0.5) > 1e-6 for v in t) for r, t in zip(rot, tra)
                   if (r == [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]).all()]
        return bool(centers) and all(centers)
    except (IndexError, ValueError, ZeroDivisionError):     # an operator ase cannot parse: its own reading reports it
        return False


def _exact(block):
    """``block`` as one whose listed operators are the whole group: ase expands the atoms by them
    alone (see :func:`_center_off_origin`).

    The one private detail of ase this uses: ``Spacegroup._centrosymmetric``, the flag
    ``Spacegroup.get_symop`` reads to add the inversion (ase 3.25.0 and 3.29.0 checked). Where the
    attribute is missing the block is read as ase reads it, with a note."""
    from ase.io.cif import CIFBlock

    class ExactBlock(CIFBlock):
        def get_spacegroup(self, subtrans_included):
            group = super().get_spacegroup(subtrans_included)
            if hasattr(group, "_centrosymmetric"):
                group._centrosymmetric = False
            elif getattr(group, "centrosymmetric", False):
                _say("this ase cannot expand a file by its listed operators alone; "
                     "the inversion center of this file is not on the origin, so atoms may be doubled")
            return group

    return ExactBlock(block.name, dict(block.items()))


def _unchecked(block, number):
    """Without spglib: one warning when the block's symbol is not ase's standard symbol of its number."""
    from ase.spacegroup.spacegroup import SpacegroupError
    try:
        from ase.spacegroup import Spacegroup
        from mace.utils.setting import NOT_CHECKED
        given = block.get("_space_group_name_h-m_alt") or block.get("_symmetry_space_group_name_h-m")
        squeeze = lambda s: "".join(str(s).split()).replace("_", "").lower()   # noqa: E731
        if given and squeeze(given) != squeeze(Spacegroup(number).symbol):
            _say("%s: %s" % (str(given).strip(), NOT_CHECKED))
    except SpacegroupError:             # a number ase's table does not hold: no symbol to compare with
        pass


class CutShort(ValueError):
    """A CIF with a row of its atom list, or of its last list, that is not whole: atoms of it are missing."""


CUT_ROW = "the file is incomplete: a row of its {what} has too few values ({n} columns)"
#: said, never refused: the atoms read against the file's own _chemical_formula_sum and _cell_formula_units_Z
MISSING_ATOMS = "some atoms may be missing from the file"
FEWER_ATOMS = "{name} states {stated}, but its atoms give {found}: " + MISSING_ATOMS + ". Check it before you run."
HYDROGEN_LEFT = "hydrogen atoms are missing from the file"
FEWER_HYDROGENS = ("{name} states H{stated:g} but lists H{found:g}: " + HYDROGEN_LEFT +
                   "; add them before you compute energies")
_FORMULA = re.compile(r"([A-Z][a-z]?)\s*(\d*\.?\d*)(?:\(\d+\))?[\s,]*")


def check_rows(path) -> None:
    """:class:`CutShort` when a loop with atom positions, or the last loop of the file, does not fill its rows. ase
    drops such a row, with the row after it, and says nothing a user sees."""
    from mace.utils.mcif import loops
    with open(path, encoding="utf-8", errors="replace") as f:
        found = list(loops(f.read()))
    for names, count, last in found:
        sites = "_atom_site_fract_x" in names
        if (sites or last) and names and count % len(names):
            raise CutShort(CUT_ROW.format(what="atom list" if sites else "last list", n=len(names)))


def _stated(text):
    """{element: count} of a ``_chemical_formula_sum`` ("C10 H12 N2 O3", "Ni0.5 O"), or None when it is not one."""
    from mace.utils.formula import ELEMENTS
    text = str(text or "").strip().strip("'\"").strip()
    out, at = {}, 0
    for m in _FORMULA.finditer(text):
        if m.start() != at or (m.group(1) not in ELEMENTS and m.group(1) != "D"):
            return None
        el = "H" if m.group(1) == "D" else m.group(1)
        try:
            out[el] = out.get(el, 0.0) + float(m.group(2) or 1)
        except ValueError:
            return None
        at = m.end()
    return out if out and at == len(text) and any(out.values()) else None


def _contents(atoms):
    """{element: atoms in the cell} of what was read, a partly occupied site by its occupancies."""
    occupancy, kinds = atoms.info.get("occupancy"), atoms.arrays.get("spacegroup_kinds")
    out = {}
    for i, symbol in enumerate(atoms.get_chemical_symbols()):
        site = (occupancy or {}).get(str(kinds[i]) if kinds is not None else str(i)) or {symbol: 1.0}
        for el, share in site.items():
            el = "H" if el == "D" else el
            out[el] = out.get(el, 0.0) + float(share)
    return out


def _formula_text(counts):
    return " ".join("%s%s" % (el, "" if abs(n - 1) < 5e-3 else "%g" % round(n, 2)) for el, n in sorted(counts.items()))


#: A^3 per atom other than hydrogen: no solid leaves less (diamond: 5.7), and few less than the second (Al2O3: 8.5)
_LEAST_VOLUME, _DENSE_VOLUME = 5.0, 8.4


def _may_be_primitive(symbol, cellpar):
    """Whether a cell can be the primitive one of a centered lattice: not with three right angles, nor in a group
    whose stated symbol begins with P (P 1 says nothing: every program writes it for a list of all atoms)."""
    if all(abs(float(x) - 90) < 1e-3 for x in cellpar[3:]):
        return False
    text = "".join(str(symbol or "").split()).strip("'\"").upper()
    return not text.startswith("P") or text == "P1"


def missing_atoms(name, formula, units, found, multiple=False, primitive=True, volume=None):
    """:data:`FEWER_ATOMS` filled in when ``found`` ({element: atoms in the cell}) holds fewer atoms than the file
    states with its ``formula`` and ``units`` (Z), else None. Silent on what files leave out or round on purpose:
    hydrogen, a formula that already is the cell's (Z times the smallest one), the primitive cell of a centered one,
    more atoms than stated (disorder without occupancies), a file without a formula. Without Z, or with ``multiple``
    (a magnetic cell is a multiple of the cell Z is for), only the ratio of the elements counts. ``primitive``:
    whether the cell can be a primitive one (:func:`_may_be_primitive`); ``volume``: the cell's, in which a Z that
    is too large for it counts as wrong. Whole numbers of atoms are compared exactly, others within 5 %."""
    stated = _stated(formula)
    heavy = {el: n for el, n in (stated or {}).items() if el != "H" and n > 0}
    if not heavy:
        return None
    ratios = {el: found.get(el, 0.0) / n for el, n in heavy.items()}
    try:
        z = 0 if multiple else int(float(str(units).split("(")[0]))
    except ValueError:
        z = 0
    exact = all(abs(n - round(n)) < 1e-3 for n in [*heavy.values(), *(found.get(el, 0.0) for el in heavy)])

    def short(k):
        return any(k * n - found.get(el, 0.0) > 0.1 + (0 if exact else 0.05) * k * n for el, n in heavy.items())

    def near(k, more):
        return not short(k) and all(found.get(el, 0.0) - k * n <= 0.1 + more * k * n for el, n in heavy.items())
    if z > 0:
        whole = all(abs(n / z - round(n / z)) < 1e-6 for n in heavy.values())
        fraction = any(z % n == 0 and near(z // n, 0.02) for n in (2, 3, 4))
        dense = volume and volume < _DENSE_VOLUME * z * sum(heavy.values())      # as likely a wrong Z
        if not short(z) or whole and near(1, 0.5) or fraction and (primitive or dense):
            return None
        k = 1 if whole and short(1) else z
        if volume and volume < _LEAST_VOLUME * k * sum(heavy.values()):
            return None
    else:
        k = max(1.0, sorted(ratios.values())[len(ratios) // 2])
        if not short(k):
            return None
        k = 1
    text = _formula_text(stated)
    if k != 1:
        text = "%d x (%s) in its cell" % (k, text)
    else:
        text = "the formula " + text
    return FEWER_ATOMS.format(name=name, stated=text, found=_formula_text(found))


def missing_hydrogen(name, formula, units, found, multiple=False):
    """:data:`FEWER_HYDROGENS` filled in when the cell holds every other atom that the file states and less hydrogen
    (deuterium is hydrogen, a partly occupied site counts by its occupancy), else None. The other elements give how
    many formulas the cell holds: one number for all of them, and one that the file's Z allows (Z, 1 when the formula
    is the whole cell's, Z/2, Z/3 or Z/4 in a primitive cell). Tolerances as in :func:`missing_atoms`."""
    stated = _stated(formula) or {}
    heavy = {el: n for el, n in stated.items() if el != "H" and n > 0}
    if not heavy or not stated.get("H"):
        return None
    try:
        z = 0 if multiple else int(float(str(units).split("(")[0]))
    except ValueError:
        z = 0
    el = max(heavy, key=heavy.get)
    k = max(1, round(found.get(el, 0.0) / heavy[el]))
    if z > 0 and k not in (z, 1) and k * 2 != z and k * 3 != z and k * 4 != z:
        return None
    if k == 1 and z > 4 and any(abs(n / z - round(n / z)) > 1e-6 for n in heavy.values()):
        return None
    exact = all(abs(n - round(n)) < 1e-3 for n in [*stated.values(), *(found.get(e, 0.0) for e in stated)])

    def allowed(n):
        return 0.1 + (0 if exact else 0.05) * k * n
    if any(abs(found.get(e, 0.0) - k * n) > allowed(n) for e, n in heavy.items()):
        return None
    listed = found.get("H", 0.0)
    if k * stated["H"] - listed <= allowed(stated["H"]):
        return None
    return FEWER_HYDROGENS.format(name=name, stated=round(k * stated["H"], 2), found=round(listed, 2))


def _missing(path, block, atoms):
    said = os.path.basename(str(path)), block.get("_chemical_formula_sum"), block.get("_cell_formula_units_z")
    found = _contents(atoms)
    symbol = block.get("_symmetry_space_group_name_h-m") or block.get("_space_group_name_h-m_alt")
    return missing_atoms(*said, found, primitive=_may_be_primitive(symbol, atoms.cell.cellpar()),
                         volume=atoms.get_volume() if atoms.cell.rank == 3 else None) or missing_hydrogen(*said, found)


_CELL_TAGS = ("_cell_length_a", "_cell_length_b", "_cell_length_c",
              "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma")


def _check_cell_tags(block):
    """NotFinite when the block gives a cell of which a parameter is missing or no number: ase then reads the atoms
    as a molecule, without a cell."""
    from mace.utils.spg import NO_CELL, NOT_FINITE, NotFinite
    values = {tag: block.get(tag) for tag in _CELL_TAGS}
    if all(v is None for v in values.values()):
        return
    for tag, value in values.items():
        try:
            float(str(value).split("(")[0])
        except ValueError:
            raise NotFinite("%s (%s %s)" % (NOT_FINITE, tag, "is missing" if value is None else "is " + str(value))
                            ) from None
    lengths = [float(str(values[tag]).split("(")[0]) for tag in _CELL_TAGS[:3]]
    if any(x <= 0 for x in lengths) and block.get("_atom_site_fract_x"):    # three zeros too: no place for an atom
        raise NotFinite("the lengths a %g, b %g and c %g %s" % (*lengths, NO_CELL))


def _check_block(block):
    """ValueError when a cell parameter or a coordinate of the block is written as an infinite or NaN number, or its
    angles form no cell."""
    from mace.utils.spg import check_cell, check_cellpar

    def numbers(tags):
        for tag in tags:
            value = block.get(tag)
            for v in value if isinstance(value, list) else [value]:
                try:
                    yield float(v)
                except (TypeError, ValueError):        # missing, "?", "." or "0.25(1)"
                    pass

    cellpar = list(numbers(_CELL_TAGS))
    check_cell(cellpar,
               list(numbers(["_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z",
                             "_atom_site_cartn_x", "_atom_site_cartn_y", "_atom_site_cartn_z"])))
    if len(cellpar) == 6:
        check_cellpar(cellpar)


def check_cif_numbers(path):
    """:func:`_check_block` for every block of a CIF that holds a structure (a caller that reads the file with ase)."""
    from ase.io.cif import parse_cif
    for block in parse_cif(str(path)):
        if block.has_structure():
            _check_block(block)


def read_cif(path, index=-1, setting=None, warn=None, **kwargs):
    """``ase.io.read(path, format="cif")`` with the element symbols read as
    :func:`element_symbol` reads them and a file without symmetry operators expanded in the setting
    it names (:func:`normalize_block`). ``index`` picks the data block (the last by default, as ase
    does); ``setting`` names the setting instead of the file; ``kwargs`` go to
    ``CIFBlock.get_atoms``. A file cut inside a row is refused (:func:`check_rows`); one that holds fewer
    atoms than it states is read, and ``warn`` (default: the reader's notes) gets the line of
    :func:`missing_atoms` or :func:`missing_hydrogen`."""
    from ase.io.cif import parse_cif
    check_rows(path)
    images, blocks = [], []
    for block in parse_cif(str(path)):
        try:
            block = normalize_block(block, setting)
            if block.has_structure():
                _check_cell_tags(block)
                images.append(block.get_atoms(**kwargs))
                blocks.append(block)
        except Exception:  # boundary: ase raises many classes on a damaged CIF; the error is raised again below
            _check_block(block)                 # an infinite or NaN number: that sentence, not what it led to
            raise
    if not images:
        # Nothing readable: let ase raise its own error for this file.
        import ase.io
        return ase.io.read(str(path), format="cif", index=index)
    from mace.utils.spg import check_cell, check_cellpar
    picked = images[index]
    for atoms in picked if isinstance(picked, list) else [picked]:
        check_cell(atoms.cell.array, atoms.positions)
        check_cellpar(atoms.cell.cellpar())
    if not isinstance(picked, list):
        line = _missing(path, blocks[index], picked)
        if line:
            (warn or _say)(line)
    return picked


def normalize_poscar_species(text: str) -> str:
    """POSCAR/CONTCAR ``text`` with a VASP 5 species line ase can read.

    ase.io.vasp looks each species up exactly, so "BI S" or "bi s" raises
    KeyError. A species that is not already an element symbol is replaced
    by :func:`element_symbol` of it ("BI" -> "Bi"); the text is returned
    unchanged when nothing needs it. A VASP 4 file (counts on line 6, the
    species only in the free-text comment line) is left as it is."""
    lines = text.splitlines(keepends=True)
    if len(lines) < 7:
        return text
    words = lines[5].split()
    if not words or not words[0][:1].isalpha():
        return text
    valid = _valid()
    fixed = []
    for w in words:
        if w.startswith(("!", "#")):
            break
        el = None if w in valid else element_symbol(w)
        fixed.append(el or w)
    if fixed == words[:len(fixed)]:
        return text
    end = "\n" if lines[5].endswith("\n") else ""
    lines[5] = "   " + " ".join(fixed + words[len(fixed):]) + end
    return "".join(lines)
