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


def read_cif(path, index=-1, setting=None, **kwargs):
    """``ase.io.read(path, format="cif")`` with the element symbols read as
    :func:`element_symbol` reads them and a file without symmetry operators expanded in the setting
    it names (:func:`normalize_block`). ``index`` picks the data block (the last by default, as ase
    does); ``setting`` names the setting instead of the file; ``kwargs`` go to
    ``CIFBlock.get_atoms``."""
    from ase.io.cif import parse_cif
    images = []
    for block in parse_cif(str(path)):
        block = normalize_block(block, setting)
        if block.has_structure():
            images.append(block.get_atoms(**kwargs))
    if not images:
        # Nothing readable: let ase raise its own error for this file.
        import ase.io
        return ase.io.read(str(path), format="cif", index=index)
    return images[index]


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
