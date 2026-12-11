"""Which setting of its space group a cell is in, and the rigid move into another one.

A space-group number alone names the group's standard setting: CRYSTAL reads "62" as P n m a, "14" as
P 2_1/c with b unique, an R group on hexagonal axes in the obverse setting, and a group with two origins
in origin choice 2 unless the deck's IFSO says 1. A structure file may hold the same group in another
setting (P b n m, P 2_1/n, I 2/a), on other axes or with another origin. This module tells them apart and
moves a structure from one to the other without changing it:

* :func:`hall_settings`, :func:`deck_hall`, :func:`operators`: the 530 settings of spglib's Hall table.
* :func:`setting_of`: the kind of cell (``standard``, ``larger_cell``, ``setting``, ``origin``, ``axes``)
  against the setting a deck declares. A cell is in a setting when every operator of that setting is an
  operator of the cell (:func:`has_operators`): a subset, so a supercell or a centered cell written in the
  primitive group is a ``larger_cell``, not another setting.
* :func:`carry`: the rigid move x' = P x + p into the cell with rows (P^-1)^T L. Nothing is idealized and
  atom i stays atom i.
* :func:`unit_by_operators`, :func:`expansion_matches`: one atom per orbit of the declared operators, and
  the proof that those atoms expand to the structure.
* :func:`block_setting`: the setting a CIF without symmetry operators names (its Hall symbol, coordinate
  system code or Hermann-Mauguin symbol, checked against the cell and the atoms), or
  :class:`SettingUnclear` when that cannot be told.
* :func:`layer_setting_of`, :data:`LAYER_SETTING_PROVED`, :func:`rod_axis_on_origin`: a slab against a
  layer group's axes and origin as CRYSTAL reads them, and a chain's operators against the cell origin.

numpy, spglib and ase are imported inside the functions: importing this module loads nothing.
"""

import re
from collections import namedtuple
from fractions import Fraction

#: what :func:`setting_of` returns; ``hall``/``symbol``/``choice`` are the cell's own entry of the Hall
#: table when it is one, else None; ``matrix``/``shift`` move the cell into the deck's setting
Setting = namedtuple("Setting", "kind number hall symbol choice origin_choice times matrix shift "
                                "deck_hall deck_symbol symprec")
#: what :func:`block_setting` returns: the Hall entry to expand the records with (None: the number's
#: standard one, as the reader does by itself), how it was found, and a line for the user (or None)
Reading = namedtuple("Reading", "hall how line")

#: two atoms closer than this (Angstrom) show that a file was expanded in the wrong setting
TOO_CLOSE = 0.5
#: the remedy every reader refusal ends with (one constant: a later way to say the setting extends it here)
REMEDY = "add the symmetry operators or the full Hermann-Mauguin symbol, or set --cif-setting (GUI: Read as…)"
#: a forced setting on a file that lists its operators
LISTS_OPERATORS = "this file lists its symmetry operators and is read by them"
NOT_CHECKED = "the setting was not checked (spglib is missing)"


class SettingUnclear(ValueError):
    """A CIF without symmetry operators whose setting cannot be told, or is told wrongly."""


def _field(obj, key):
    return getattr(obj, key) if hasattr(obj, key) else obj[key]


_TABLE = {}
_OPS = {}


def _clean(symbol):
    """spglib's "P 2_1/c" as files and CRYSTAL write it: "P 21/c"."""
    return str(symbol).replace("_", "").strip()


def _entries(number):
    """[(hall, choice, own symbol, hall symbol, full symbol)] of one space-group type, the standard first."""
    if not _TABLE:
        import spglib
        table = {}
        for hall in range(1, 531):
            t = spglib.get_spacegroup_type(hall)
            international = str(_field(t, "international"))
            own = international.split("=")[1] if "=" in international else international
            table.setdefault(int(_field(t, "number")), []).append(
                (hall, str(_field(t, "choice")), _clean(own), str(_field(t, "hall_symbol")).strip(),
                 _clean(_field(t, "international_full"))))
        # whole, in one step: a thread reading at the same time (two CIFs read at once by the GUI server's request
        # threads) sees an empty table and builds its own, never a part of this one
        _TABLE.update(table)
    return _TABLE.get(int(number), [])


def hall_settings(number):
    """[(hall, choice, symbol, hall symbol)]: every setting of space group ``number`` in spglib's table,
    the standard one first. ``symbol`` is the setting's own ("P b n m", "P 1 21/n 1")."""
    return [e[:4] for e in _entries(number)]


def type_symbol(number):
    """The symbol of the group's standard setting, the one a number means: "P n m a", "P 21/c"."""
    import spglib
    t = spglib.get_spacegroup_type(_entries(number)[0][0])
    return _clean(str(_field(t, "international")).split("=")[0])


def _symbol_of(hall):
    import spglib
    number = int(_field(spglib.get_spacegroup_type(hall), "number"))
    return [e[2] for e in _entries(number) if e[0] == hall][0]


def deck_hall(number, origin_choice=None, rhombohedral=False):
    """The Hall entry a CRYSTAL deck (number, IFHR, IFSO) declares: the number's first entry; for a
    group with two origins choice 2 unless ``origin_choice`` is 1; for an R group the hexagonal entry
    unless ``rhombohedral``."""
    by_choice = {choice: hall for hall, choice, _s, _h in hall_settings(number)}
    if "H" in by_choice:
        return by_choice["R" if rhombohedral else "H"]
    if "2" in by_choice:
        return by_choice["1" if origin_choice == 1 else "2"]
    return hall_settings(number)[0][0]


def operators(hall):
    """[(rotation, translation)] of one Hall entry (integer 3x3 arrays, translations in [0, 1))."""
    if hall not in _OPS:
        import numpy as np
        import spglib
        db = spglib.get_symmetry_from_database(int(hall))
        _OPS[hall] = [(np.array(r, dtype=int), np.array(t, dtype=float) % 1.0)
                      for r, t in zip(_field(db, "rotations"), _field(db, "translations"))]
    return _OPS[hall]


def _tolerance(symprec, shortest_edge):
    return max(1e-4, float(symprec) / max(float(shortest_edge), 1e-9))


def has_operators(cell_ops, hall_ops, symprec, shortest_edge):
    """True when every operator of ``hall_ops`` is one of ``cell_ops``: rotations equal as integers,
    translations equal modulo 1 within the fractional size of ``symprec`` (never below 1e-4), which is
    how far spglib's translations of a noisy cell sit from the table's multiples of 1/24."""
    import numpy as np
    tol = _tolerance(symprec, shortest_edge)
    # as arrays (a loop over the pairs took most of a 16-atom cell's read): the cell's rotations rounded, the
    # Hall rotations as given; each rotation is one integer key (exact for integer entries), and the translations
    # are compared only on the pairs whose rotations are equal
    cell_ops, hall_ops = list(cell_ops), list(hall_ops)
    R_h = np.asarray([r for r, _ in hall_ops], dtype=float).reshape(-1, 3, 3)
    T_h = np.asarray([t for _, t in hall_ops], dtype=float).reshape(-1, 3)
    if not len(R_h):
        return True
    R_c = np.rint(np.asarray([r for r, _ in cell_ops], dtype=float).reshape(-1, 3, 3)).astype(np.int64)
    T_c = np.asarray([t for _, t in cell_ops], dtype=float).reshape(-1, 3)
    if not len(R_c):
        return False
    if not np.array_equal(R_h, np.rint(R_h)):       # a fractional entry equals no integer rotation
        return False
    R_h = np.rint(R_h).astype(np.int64)
    base = 2 * int(max(np.abs(R_c).max(), np.abs(R_h).max())) + 1
    if base ** 9 < 2 ** 62:
        weight = base ** np.arange(9, dtype=np.int64)
        k_h = (R_h.reshape(-1, 9) + base // 2) @ weight
        k_c = (R_c.reshape(-1, 9) + base // 2) @ weight
        i, j = np.nonzero(k_h[:, None] == k_c[None])
    else:                                            # entries too large for one key: every pair compared
        i, j = np.nonzero((R_h[:, None] == R_c[None]).all(axis=(2, 3)))
    near = (np.abs((T_h[i] - T_c[j] + 0.5) % 1.0 - 0.5) < tol).all(axis=1)
    found = np.zeros(len(R_h), dtype=bool)
    found[i[near]] = True
    return bool(found.all())


def _moved_ops(ops, matrix, shift):
    """The operators of a cell after x' = P x + p."""
    import numpy as np
    P = np.asarray(matrix, dtype=float)
    p = np.asarray(shift, dtype=float)
    Pi = np.linalg.inv(P)
    out = []
    for r, t in ops:
        r2 = P @ np.asarray(r, dtype=float) @ Pi
        out.append((np.rint(r2).astype(int), (P @ np.asarray(t, dtype=float) + p - r2 @ p) % 1.0))
    return out


def _is_identity(matrix):
    import numpy as np
    return bool(np.allclose(np.asarray(matrix, dtype=float), np.eye(3), atol=1e-6))


def _rhombohedral_cell(lattice):
    """a = b = c and alpha = beta = gamma, not 90 degrees: a cell on rhombohedral axes."""
    import numpy as np
    L = np.asarray(lattice, dtype=float)
    n = np.linalg.norm(L, axis=1)
    cos = [float(L[i] @ L[j] / (n[i] * n[j])) for i, j in ((1, 2), (0, 2), (0, 1))]
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return bool(np.ptp(n) < 1e-3 * n.max() and np.ptp(ang) < 1e-3 and abs(ang[0] - 90.0) > 1e-3)


def setting_of(lattice, frac, numbers, symprec=1e-5, deck=None):
    """The :class:`Setting` of a cell against the Hall entry ``deck`` a CRYSTAL deck would declare
    (default: :func:`deck_hall` of spglib's group, hexagonal or rhombohedral by the cell's shape), or
    None when spglib finds no group or a group other than the deck's.

    ``standard``: the deck's operators are the cell's. ``larger_cell``: they are, and the cell has
    ``times`` as many (extra translations). ``setting``: another entry of the number fits. ``origin``:
    none fits and a shift of the origin makes the deck's fit. ``axes``: none fits and the axes change
    too. For the last three ``matrix`` and ``shift`` are the move (:func:`carry`), and ``times`` is
    above 1 when the moved cell would still be larger than the conventional one."""
    import numpy as np
    import spglib
    L = np.asarray(lattice, dtype=float)
    cell = (L, np.asarray(frac, dtype=float), list(numbers))
    ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if ds is None:
        return None
    number = int(_field(ds, "number"))
    if deck is None:
        deck = deck_hall(number, 2, _rhombohedral_cell(L))
    entries = _entries(number)
    if deck not in [e[0] for e in entries]:
        return None
    edge = float(np.linalg.norm(L, axis=1).min())
    ops = list(zip(_field(ds, "rotations"), _field(ds, "translations")))
    deck_ops = operators(deck)
    by_hall = {e[0]: e for e in entries}
    deck_symbol = type_symbol(number)

    def made(kind, hall, times, matrix=None, shift=None):
        entry = by_hall.get(hall)
        choice = entry[1] if entry else None
        origin = int(choice[0]) if choice and choice[0] in "12" and not choice[0:2].isalpha() \
            and any(e[1][:1] == "2" for e in entries) and any(e[1][:1] == "1" for e in entries) else None
        return Setting(kind, number, hall, entry[2] if entry else None, choice, origin, times,
                       None if matrix is None else np.asarray(matrix, dtype=float),
                       None if shift is None else np.asarray(shift, dtype=float), deck, deck_symbol, symprec)

    if has_operators(ops, deck_ops, symprec, edge):
        times = max(1, len(ops) // len(deck_ops))
        return made("standard" if times == 1 else "larger_cell", deck, times)
    own = None
    for hall, _choice, _symbol, _hs, _full in entries:
        if hall != deck and has_operators(ops, operators(hall), symprec, edge):
            own = hall
            break
    asked = spglib.get_symmetry_dataset(cell, symprec=symprec, hall_number=int(deck))
    if asked is None:
        return None
    P = np.array(_field(asked, "transformation_matrix"), dtype=float)
    p = np.array(_field(asked, "origin_shift"), dtype=float)
    # the shift alone first: spglib's matrix may only rename the axes (P -1, a shifted monoclinic cell)
    for matrix, shift in ((np.eye(3), np.linalg.solve(P, p)), (P, p)):
        moved = _moved_ops(ops, matrix, shift)
        if has_operators(moved, deck_ops, symprec, edge):
            times = max(1, len(ops) // len(deck_ops))
            kind = "setting" if own is not None else ("origin" if _is_identity(matrix) else "axes")
            return made(kind, own, times, matrix, shift % 1.0)
    return made("setting" if own is not None else "axes", own, 0, P, p % 1.0)


def carry(lattice, frac, matrix, shift):
    """(lattice, fractional positions) after the rigid move x' = P x + p: rows L' = (P^-1)^T L. The
    positions are not wrapped. ValueError unless det P = 1 (a move that keeps the cell's volume)."""
    import numpy as np
    P = np.asarray(matrix, dtype=float)
    if abs(np.linalg.det(P) - 1.0) > 1e-6:
        raise ValueError("the change of cell does not keep the volume (determinant %.4g)" % np.linalg.det(P))
    L = np.linalg.inv(P).T @ np.asarray(lattice, dtype=float)
    x = np.asarray(frac, dtype=float).reshape(-1, 3) @ P.T + np.asarray(shift, dtype=float)
    return L, x


def _orbit(point, hall_ops):
    import numpy as np
    return np.array([(r @ point + t) % 1.0 for r, t in hall_ops])


def _close(a, b, tol):
    import numpy as np
    return np.all(np.abs((np.asarray(a) - np.asarray(b) + 0.5) % 1.0 - 0.5) < tol, axis=-1)


def unit_by_operators(frac, numbers, hall_ops, symprec, shortest_edge=1.0, first=()):
    """Indices of one atom per orbit of ``hall_ops``: the atoms ``first`` names (a file's own records)
    are kept, then the first atom of every orbit none of them reaches."""
    import numpy as np
    x = np.asarray(frac, dtype=float) % 1.0
    tol = _tolerance(symprec, shortest_edge)
    covered = np.zeros(len(x), dtype=bool)
    unit = []
    for i in list(first) + list(range(len(x))):
        if covered[i]:
            continue
        unit.append(i)
        for image in _orbit(x[i], hall_ops):
            covered |= _close(x, image, tol) & (np.asarray(numbers) == numbers[i])
        covered[i] = True
    return sorted(unit) if not first else unit


def expand(frac, numbers, hall_ops, symprec, shortest_edge=1.0):
    """(positions, numbers): every atom the operators make from the given ones (each once)."""
    import numpy as np
    tol = _tolerance(symprec, shortest_edge)
    out, kinds = [], []
    for point, z in zip(np.asarray(frac, dtype=float), numbers):
        for image in _orbit(np.asarray(point) % 1.0, hall_ops):
            same = [k for k, q in enumerate(out) if kinds[k] == z and _close(q, image, tol)]
            if not same:
                out.append(image)
                kinds.append(z)
    return np.array(out).reshape(-1, 3), kinds


def expansion_matches(lattice, unit_frac, unit_numbers, hall_ops, frac, numbers, symprec):
    """True when the unit's atoms, expanded by ``hall_ops``, are the cell's atoms: the same count, and
    every expanded atom on a cell atom of the same element within ``symprec`` (minimum image)."""
    import numpy as np
    L = np.asarray(lattice, dtype=float)
    edge = float(np.linalg.norm(L, axis=1).min())
    got, kinds = expand(unit_frac, unit_numbers, hall_ops, symprec, edge)
    x = np.asarray(frac, dtype=float) % 1.0
    if len(got) != len(x):
        return False
    reach = max(float(symprec), 1e-6)
    numbers = np.asarray(numbers)
    for q, z in zip(got, kinds):
        d = (x[numbers == z] - q + 0.5) % 1.0 - 0.5
        if not len(d) or float(np.linalg.norm(d @ L, axis=1).min()) > reach:
            return False
    return True


# ------------------------------------------------------------------ text
def _fraction(value):
    f = Fraction(float(value)).limit_denominator(24)
    return str(f) if abs(float(f) - float(value)) < 1e-4 else "%.4f" % float(value)


def xyz_text(rotation, translation):
    """An operator as a CIF writes it: "-x+1/2,y,z+1/2"."""
    parts = []
    for i in range(3):
        s = ""
        for j, v in enumerate("xyz"):
            c = int(round(float(rotation[i][j])))
            if c:
                s += ("+" if c > 0 else "-") + (v if abs(c) == 1 else "%d%s" % (abs(c), v))
        f = Fraction(float(translation[i])).limit_denominator(24) % 1
        if f:
            s += "+" + str(f)
        parts.append(s.lstrip("+") or "0")
    return ",".join(parts)


def change_text(matrix, shift):
    """What a move does, in words: "a' = b, b' = c, c' = a", "origin moved by (1/4, 3/4, 0)", or both
    joined by "; "."""
    import numpy as np
    parts = []
    if not _is_identity(matrix):
        Q = np.linalg.inv(np.asarray(matrix, dtype=float)).T          # rows: the new axes in the old ones
        axes = []
        for i, new in enumerate("abc"):
            s = ""
            for j, old in enumerate("abc"):
                c = Q[i][j]
                if abs(c) < 1e-6:
                    continue
                size = "" if abs(abs(c) - 1.0) < 1e-6 else _fraction(abs(c)) + " "
                s += (" - " if c < 0 else " + ") + size + old
            s = s[3:] if s.startswith(" + ") else "-" + s[3:]
            axes.append("%s' = %s" % (new, s))
        parts.append(", ".join(axes))
    p = np.asarray(shift, dtype=float) % 1.0
    p[np.abs(p - 1.0) < 1e-6] = 0.0
    if np.any(p > 1e-6):
        parts.append("origin moved by (%s)" % ", ".join(_fraction(v) for v in p))
    return "; ".join(parts)


# ------------------------------------------------------------------ a CIF without operators
_HALL_TAGS = ("_space_group_name_hall", "_symmetry_space_group_name_hall", "_space_group.name_hall")
_CODE_TAGS = ("_space_group_it_coordinate_system_code", "_space_group.it_coordinate_system_code")
_HM_TAGS = ("_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m", "_space_group.name_h-m_alt",
            "_space_group.name_h-m_full", "_symmetry_space_group_name_h-m_full")
_SUFFIX = re.compile(r"(?::\s*([A-Za-z0-9-]+)|\s+([SZHRszhr]))\s*$")
_SUFFIX_CHOICE = {"1": "1", "2": "2", "s": "1", "z": "2", "h": "H", "r": "R"}


def _norm(symbol):
    return re.sub(r"[\s_()]", "", str(symbol)).lower()


def _monoclinic_short(full):
    """"P 1 21/n 1" -> "P 21/n": the short form of a monoclinic setting's full symbol."""
    words = full.split()
    kept = [w for w in words[1:] if w != "1"]
    return " ".join(words[:1] + kept) if len(words) == 4 and len(kept) == 1 else None


def _same_symbol(given, name, number):
    """A file's symbol against a table name: spaces, underscores and case ignored; the table's e glide
    also as the a, b or c older tables print; "-3" also as "3" for the cubic groups."""
    a, b = _norm(given), _norm(name)
    if number >= 195:
        a, b = a.replace("-3", "3"), b.replace("-3", "3")
    pattern = "".join("[abce]" if ch == "e" else re.escape(ch) for ch in b)
    return re.fullmatch(pattern, a) is not None


def _names(entry, number, standard):
    hall, _choice, own, _hs, full = entry
    names = {own, full}
    if 3 <= number <= 15:
        short = _monoclinic_short(full)
        if short:
            names.add(short)
    if standard:
        names.add(type_symbol(number))
    return names


def _snapped_metric(cellpar):
    """The metric tensor with lengths equal within 1e-4 (relative) made equal and angles within 0.01
    degree of 90 or of each other made so: what a file's rounded cell means."""
    import numpy as np
    a, b, c, al, be, ga = (float(v) for v in cellpar)
    lengths, angles = [a, b, c], [al, be, ga]
    for i in range(3):
        for j in range(i):
            if abs(lengths[i] - lengths[j]) <= 1e-4 * max(lengths[i], lengths[j]):
                lengths[i] = lengths[j]
            if abs(angles[i] - angles[j]) <= 0.01:
                angles[i] = angles[j]
        if abs(angles[i] - 90.0) <= 0.01:
            angles[i] = 90.0
    cos = [np.cos(np.radians(v)) if v != 90.0 else 0.0 for v in angles]
    a, b, c = lengths
    return np.array([[a * a, a * b * cos[2], a * c * cos[1]],
                     [a * b * cos[2], b * b, b * c * cos[0]],
                     [a * c * cos[1], b * c * cos[0], c * c]]), angles


def _fits_metric(hall, metric):
    import numpy as np
    scale = float(np.abs(metric).max())
    return all(np.abs(r.T @ metric @ r - metric).max() < 1e-6 * scale for r, _t in operators(hall))


def _expanded(hall, cellpar, records):
    """The records expanded by the entry's operators as ase Atoms (images within 1e-3 are one atom)."""
    import numpy as np
    from ase import Atoms
    symbols, positions = records
    points, kinds = [], []
    ops = operators(hall)
    for symbol, point in zip(symbols, positions):
        for image in _orbit(np.asarray(point, dtype=float), ops):
            if not any(k == symbol and _close(q, image, 1e-3) for q, k in zip(points, kinds)):
                points.append(image)
                kinds.append(symbol)
    return Atoms(symbols=kinds, scaled_positions=points, cell=_cell(cellpar), pbc=True)


def _shortest(atoms):
    """The shortest distance between two atoms when it is under TOO_CLOSE, else None."""
    from ase.neighborlist import neighbor_list
    d = neighbor_list("d", atoms, TOO_CLOSE)
    return float(d.min()) if len(d) else None


def _too_close(hall, cellpar, records):
    """The shortest distance when the records, expanded by the entry's operators, put two atoms under
    TOO_CLOSE (a wrong reading), else None."""
    return _shortest(_expanded(hall, cellpar, records))


def _cell(cellpar):
    from ase.geometry import cellpar_to_cell
    return cellpar_to_cell([float(v) for v in cellpar])


def _op_key(hall):
    return frozenset((tuple(int(v) for v in r.ravel()), tuple(int(round(float(v) * 24)) % 24 for v in t))
                     for r, t in operators(hall))


def _listed(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def block_number(tags):
    """The space-group number a block names (1-230), or None."""
    for tag in ("_space_group_it_number", "_symmetry_int_tables_number", "_space_group.it_number"):
        try:
            number = int(str(tags.get(tag)).split("(")[0])
        except (TypeError, ValueError):
            continue
        return number if 1 <= number <= 230 else None
    return None


def forced_entry(number, forced):
    """The Hall entry a forced setting names for space group ``number``: ``standard``, a choice code of
    spglib's table (``cab``, ``b2``), ``origin1``, ``origin2``, ``hexagonal``, ``rhombohedral``, or a
    Hall number. ValueError lists the valid values."""
    entries = _entries(number)
    words = {"standard": entries[0][1], "origin1": "1", "origin2": "2", "hexagonal": "H", "rhombohedral": "R"}
    key = str(forced).strip()
    for e in entries:
        if key == str(e[0]) or e[1].lower() == words.get(key.lower(), key).lower():
            return e
    valid = ["standard"] + [e[1] for e in entries if e[1] and e[1] not in ("1", "2", "H", "R")]
    valid += [w for w, c in (("origin1", "1"), ("origin2", "2"), ("hexagonal", "H"), ("rhombohedral", "R"))
              if any(e[1] == c for e in entries)]
    raise ValueError("'%s' is not a setting of No. %d: %s" % (forced, number, ", ".join(valid)))


def _candidates(tags, cellpar, number):
    """D-4 steps 1-3: (entries that the file's names and cell allow, how they were named or None, the
    symbol given or None). SettingUnclear when the symbol is unknown or the cell contradicts it."""
    entries = _entries(number)
    standard = entries[0]
    by_choice = {e[1]: e for e in entries}
    two_origins = "1" in by_choice and "2" in by_choice
    on_r = "H" in by_choice
    metric, angles = _snapped_metric(cellpar)

    def is_standard(entry):
        return entry[0] == standard[0] or (two_origins and entry[1] in ("1", "2")) or (on_r and entry[1] in "HR")

    candidates, how, given = None, None, None
    for tag in _HALL_TAGS:                                   # 1. named outright
        value = tags.get(tag)
        if isinstance(value, str) and value.strip() not in ("", "?", "."):
            hit = [e for e in entries if _norm(e[3]) == _norm(value)]
            if hit:
                candidates, how = hit, "its Hall symbol '%s'" % value.strip()
                break
    if candidates is None:
        for tag in _CODE_TAGS:
            value = tags.get(tag)
            if value is not None and str(value).strip() not in ("", "?", "."):
                system_choice = str(value).strip().lower()
                hit = [e for e in entries if e[1].lower() == system_choice]
                if hit and not (two_origins and system_choice in ("1", "2")):
                    candidates, how = hit, "its coordinate system code '%s'" % str(value).strip()
                    break
    short_only = plain = False
    if candidates is None:                                   # 2. the Hermann-Mauguin symbol
        for tag in _HM_TAGS:
            value = tags.get(tag)
            if isinstance(value, str) and value.strip() not in ("", "?", "."):
                given = value.strip()
                break
        if given is not None:
            bare, wanted = given, None
            m = _SUFFIX.search(given)
            if m:
                code = (m.group(1) or m.group(2)).lower()
                wanted = _SUFFIX_CHOICE.get(code, code)
                bare = given[:m.start()].strip()
            if _same_symbol(bare, type_symbol(number), number):
                # the type's own symbol names the standard setting (some tables print it for another entry too)
                candidates = [e for e in entries if is_standard(e)]
                plain = True
            else:
                candidates = [e for e in entries
                              if any(_same_symbol(bare, name, number) for name in _names(e, number, False))]
            if wanted is not None:
                narrowed = [e for e in candidates if e[1].lower() == wanted.lower()]
                # an origin suffix on a group with one origin, or axes on a group without R axes, says nothing
                if narrowed or wanted.lower() in [e[1].lower() for e in entries]:
                    candidates = narrowed
            if not candidates:
                raise SettingUnclear("the symbol '%s' is not a setting of No. %d that MACE knows; %s"
                                     % (given, number, REMEDY))
            how = "its symbol '%s'" % given
            short_only = 3 <= number <= 15 and len(bare.split()) < 4 and \
                not any(_norm(bare) == _norm(e[4]) for e in candidates)
    if candidates is None:
        candidates = [e for e in entries if is_standard(e)]
        short_only = plain = 3 <= number <= 15
    square = short_only and all(v == 90.0 for v in angles)   # 3. the cell
    if square and not plain:
        raise SettingUnclear("the cell has three right angles, so nothing tells which axis of '%s' (No. %d) "
                             "is the unique one; %s" % (given, number, REMEDY))
    if square:
        how = "%sthree right angles: b taken as the unique axis" % (how + ", " if how else "")
    fitting = [e for e in candidates if _fits_metric(e[0], metric)]
    if not fitting:
        raise SettingUnclear("the cell does not fit %s (No. %d); %s"
                             % (_listed(sorted({e[2] for e in candidates})), number, REMEDY))
    if two_origins and not all(e[1] in ("1", "2") for e in fitting):
        raise SettingUnclear("No. %d has two origin choices and %s is not on its standard axes; %s"
                             % (number, "'%s'" % given if given else "this file", REMEDY))
    return fitting, how, given


def block_setting(tags, cellpar, records, forced=None):
    """The setting a CIF block without symmetry operators is in: a :class:`Reading`, or
    :class:`SettingUnclear` when the file names a setting MACE does not know, when its cell or its
    atoms contradict the setting, or when two settings fit.

    ``tags``: the block's tags (lower-case names) with at least the space-group number; ``cellpar``:
    a, b, c, alpha, beta, gamma; ``records``: (element symbols, fractional positions) of the atom-site
    loop. Read in this order: the Hall symbol and the coordinate system code (they name a setting
    outright), the Hermann-Mauguin symbol with its origin and axes suffix, the cell's metric, then the
    atoms (two atoms closer than 0.5 Angstrom mean a wrong reading). A group with two origins on its
    standard axes is left to the origin logic of the readers (hall None).

    ``forced`` (:func:`forced_entry`'s values) names the setting instead: the file's names and cell
    are not consulted, the atoms still are."""
    number = block_number(tags)
    if number is None or number == 1:
        return Reading(None, None, None)
    entries = _entries(number)
    standard = entries[0]
    metric, _angles = _snapped_metric(cellpar)
    have_atoms = bool(records and records[0])
    if forced is not None:
        try:
            fitting, how, given = [forced_entry(number, forced)], "the setting given", None
        except ValueError as e:
            raise SettingUnclear(str(e))
    else:
        fitting, how, given = _candidates(tags, cellpar, number)
        if "1" in [e[1] for e in entries] and "2" in [e[1] for e in entries]:
            return Reading(None, how, None)
    named = forced is not None or how is not None
    close = {e[0]: (_too_close(e[0], cellpar, records) if have_atoms else None) for e in fitting}
    sets = {}
    for e in fitting:
        if close[e[0]] is None:
            sets.setdefault(_op_key(e[0]), e)
    if len(sets) > 1:
        raise SettingUnclear("these coordinates fit %s; %s" % (_listed([e[2] for e in sets.values()]), REMEDY))
    if not sets:
        others = [e for e in entries if e not in fitting and _fits_metric(e[0], metric)
                  and _too_close(e[0], cellpar, records) is None]
        if others:
            raise SettingUnclear("these coordinates fit %s, not %s (two atoms %.2f A apart); %s"
                                 % (_listed([e[2] for e in others]), _listed(sorted({e[2] for e in fitting})),
                                    min(close.values()), REMEDY))
        chosen = fitting[0]
        line = ("no symmetry operators in the file and atoms closer than %.1f A in every setting of No. %d: "
                "read as %s, the setting was not checked" % (TOO_CLOSE, number, chosen[2]))
        return Reading(None if chosen[0] == standard[0] and forced is None else chosen[0], how, line)
    chosen = list(sets.values())[0]
    if forced is not None:
        return Reading(chosen[0], how, None)
    if chosen[0] == standard[0]:
        line = None if (named or given) else "no operators and no setting named: read as %s" % chosen[2]
        if how and how.endswith("unique axis"):
            line = "the cell has three right angles: read as %s, b unique" % chosen[2]
        return Reading(None, how, line)
    where = how or ("its rhombohedral cell" if chosen[1] == "R" else "its cell")
    axes = " on rhombohedral axes" if chosen[1] == "R" else ""
    return Reading(chosen[0], how, "no symmetry operators in the file: read as %s%s (from %s)"
                   % (chosen[2], axes, where))


def _has_group(atoms, halls, symprec):
    """(True when the atoms have every operator of one of the Hall entries, the group spglib finds)."""
    import numpy as np
    import spglib
    ds = spglib.get_symmetry_dataset((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
                                     symprec=symprec)
    if ds is None:
        return False, None
    ops = list(zip(_field(ds, "rotations"), _field(ds, "translations")))
    edge = float(np.linalg.norm(atoms.cell.array, axis=1).min())
    return any(has_operators(ops, operators(h), symprec, edge) for h in halls), int(_field(ds, "number"))


def identity_loop_reading(tags, cellpar, records, symprec=1e-2):
    """For a block that names a space group above 1 but whose operator loop holds only the identity:
    (Hall entry to expand the atoms with, None when the listed atoms are the complete cell and have the
    group, 0 when they are read as the cell although they do not; a line for the user, or None).

    Both readings are tried and the atoms decide. As the complete cell: the listed atoms have every
    operator of the named group (in a setting the file's names and cell allow; a higher group counts,
    as for a layer whose atoms all lie in one plane). As the asymmetric unit: the atoms expanded by the
    named group have no two atoms too close. One fits: it is used and the line says which. Both fit
    and the expansion adds no atom: the complete cell, silently. Neither fits: the listed atoms, as the
    file's loop says and as they were always read, with a line that names the group they have. Both
    fit with different atoms: :class:`SettingUnclear`."""
    from ase import Atoms
    number = block_number(tags)
    if number is None or number == 1 or not (records and records[0]):
        return None, None
    name = type_symbol(number)
    listed = Atoms(symbols=list(records[0]), scaled_positions=[list(p) for p in records[1]],
                   cell=_cell(cellpar), pbc=True)
    try:
        fitting = _candidates(tags, cellpar, number)[0]
    except SettingUnclear:
        fitting = []
    halls = [e[0] for e in fitting] or [e[0] for e in _entries(number)]
    complete, listed_group = _has_group(listed, halls, symprec)
    complete = complete and _shortest(listed) is None
    units = []
    for e in fitting:
        atoms = _expanded(e[0], cellpar, records)
        if _shortest(atoms) is None:
            units.append((len(atoms), 0 if e[1] in ("2", "") else 1, e))
    units.sort(key=lambda u: u[:2])
    if units and complete:
        if units[0][0] == len(listed):
            return None, None
        raise SettingUnclear("this file names %s (No. %d) with only x,y,z listed; its atoms fit the group as "
                             "the cell (%d atoms) and as the asymmetric unit (%d atoms); %s"
                             % (name, number, len(listed), units[0][0], REMEDY))
    if units:
        if len(units) > 1 and units[0][:2] == units[1][:2]:
            raise SettingUnclear("this file names %s (No. %d) with only x,y,z listed, and its atoms fit %s; %s"
                                 % (name, number, _listed([u[2][2] for u in units]), REMEDY))
        n, _rank, entry = units[0]
        return entry[0], ("this file names %s but lists only the identity operator: the atoms are read as "
                          "the asymmetric unit (%d atoms in the cell)" % (entry[2], n))
    if complete:
        return None, ("this file names %s but lists only the identity operator: the atoms are read as "
                      "the complete cell (%d atoms)" % (name, len(listed)))
    # neither fits: the operator loop is what the file says, so the listed atoms are the cell, as they always were
    return 0, ("this file names %s (No. %d) but lists only the identity operator and its atoms have No. %s: "
                  "read as the complete cell (%d atoms)" % (name, number, listed_group, len(listed)))


# ------------------------------------------------------------------ slabs and chains
#: CRYSTAL's layer group -> the Hall entry (spglib's table) whose operators CRYSTAL applies for it, with z
#: as the layer's normal. Data, not a rule: for every group CRYSTAL23 (1.0.1) built, from three species on
#: general positions, exactly the orbit of this entry's operators and of no other entry of the row's space
#: group (80 TESTGEOM runs; a second, independent structure for 20, 27-36, 52, 54, 62 and 64, whose axes or
#: origin are not those of spglib's standard layer setting: a quarter turn about z for 20 and 27-36, origin
#: choice 2 for 52, 62 and 64, another origin for 54). A group missing here is written unchecked, with a warning.
LAYER_SETTING_PROVED = {
    1: 1, 2: 2, 3: 4, 4: 19, 5: 24, 6: 58, 7: 75, 8: 5, 9: 8, 10: 16, 11: 20, 12: 27, 13: 37, 14: 59, 15: 62,
    16: 70, 17: 78, 18: 87, 19: 108, 20: 111, 21: 112, 22: 119, 23: 125, 24: 137, 25: 161, 26: 173, 27: 126,
    28: 131, 29: 130, 30: 139, 31: 157, 32: 135, 33: 145, 34: 152, 35: 188, 36: 194, 37: 227, 38: 244,
    39: 239, 40: 279, 41: 263, 42: 231, 43: 256, 44: 273, 45: 259, 46: 234, 47: 310, 48: 316, 49: 349,
    50: 355, 51: 357, 52: 360, 53: 366, 54: 367, 55: 376, 56: 377, 57: 388, 58: 390, 59: 392, 60: 394,
    61: 400, 62: 403, 63: 406, 64: 409, 65: 430, 66: 435, 67: 438, 68: 439, 69: 446, 70: 447, 71: 454,
    72: 456, 73: 462, 74: 468, 75: 469, 76: 471, 77: 477, 78: 481, 79: 483, 80: 485,
}

#: what :func:`layer_setting_of` returns. ``number_crystal``/``symbol``: the slab's own layer group (CRYSTAL's
#: number, spglib's symbol). Against the group a deck names: ``proved`` (CRYSTAL's operators for it are
#: known), ``in_plane_standard`` (the slab has them: rotations and in-plane translations; None when not
#: proved), ``z_shift`` (the fractional z of the plane its z-reversing operations act about; None without
#: one), ``z_ok`` (that plane is on z = 0 or 1/2 of the cell), ``matrix``/``shift`` (the move x' = P x + p
#: onto CRYSTAL's axes and origin when the slab is not on them and the move is known, else None)
LayerSetting = namedtuple("LayerSetting", "number_crystal symbol in_plane_standard z_shift z_ok matrix shift proved")


def spglib_errors():
    """What a spglib call raises for a cell it cannot take or finds no group for: TypeError (a malformed cell,
    spglib up to 2.6) and spglib's own error class (2.7 and later, where a failed search raises it once
    spglib's old error handling is off; earlier versions return None instead)."""
    import spglib
    own = getattr(getattr(spglib, "error", None), "SpglibError", None)
    return (TypeError, own) if isinstance(own, type) and issubclass(own, Exception) else (TypeError,)


def _layer_finder():
    import spglib
    return getattr(spglib, "get_symmetry_layerdataset", None) or getattr(spglib, "get_layergroup", None)


def _flat(ops):
    """Operators with the z part of the translation dropped (a layer's plane may sit anywhere in the cell)."""
    import numpy as np
    return [(np.rint(np.asarray(r)).astype(int), np.array([float(t[0]), float(t[1]), 0.0])) for r, t in ops]


def _layer_probe(group):
    """spglib's (matrix, shift) from CRYSTAL's axes of layer group ``group`` to its standard layer setting:
    read from a small slab built with exactly CRYSTAL's operators."""
    import math
    import numpy as np
    a, b, gamma = ((3.1, 3.7, 75.0) if group <= 7 else (3.1, 4.3, 90.0) if group <= 48
                   else (3.4, 3.4, 90.0) if group <= 64 else (3.4, 3.4, 120.0))
    g = math.radians(gamma)
    lattice = np.array([[a, 0.0, 0.0], [b * math.cos(g), b * math.sin(g), 0.0], [0.0, 0.0, 20.0]])
    seeds = (((0.123, 0.271, 0.04), 6), ((0.377, 0.089, -0.06), 7), ((0.61, 0.83, 0.1), 8))
    frac, numbers = [], []
    for point, z in seeds:
        images = []
        for r, t in operators(LAYER_SETTING_PROVED[group]):
            q = r @ np.array(point) + t
            q[:2] %= 1.0
            if not any(np.allclose(q, o, atol=1e-6) for o in images):
                images.append(q)
        frac += images
        numbers += [z] * len(images)
    ds = _layer_finder()((lattice, frac, numbers), aperiodic_dir=2, symprec=1e-5)
    return np.array(_field(ds, "transformation_matrix"), dtype=float), np.array(_field(ds, "origin_shift"), dtype=float)


def layer_setting_of(lattice, frac, numbers, symprec=1e-5, group=None):
    """The :class:`LayerSetting` of a slab (c the layer's normal) against layer group ``group`` as CRYSTAL
    reads it (default: the slab's own group); None when this spglib has no layer groups or finds none.

    A slab is on a group's axes when every operator CRYSTAL applies for the group is an operator of the
    slab, the z part of the translations aside (:func:`has_operators`' rule). In z a group that reverses z
    has its plane where the slab's z-reversing operations put it; a deck measures z from 0 or 1/2 of the
    cell, so only those two pass."""
    import numpy as np
    from mace.core.layer_groups import crystal_number
    finder = _layer_finder()
    if finder is None:
        return None
    L = np.asarray(lattice, dtype=float)
    try:
        ds = finder((L, np.asarray(frac, dtype=float).reshape(-1, 3), [int(z) for z in numbers]),
                    aperiodic_dir=2, symprec=symprec)
    except spglib_errors():
        ds = None
    if ds is None:
        return None
    symbol = str(_field(ds, "international"))
    own = crystal_number(symbol, _field(ds, "number"))
    group = own if group is None else int(group)
    ops = list(zip(_field(ds, "rotations"), _field(ds, "translations")))
    planes = [float(t[2]) % 1.0 for r, t in ops if int(round(float(r[2][2]))) == -1]
    tol_z = 2.0 * _tolerance(symprec, np.linalg.norm(L[2]))
    z_ok = all(abs((p + 0.5) % 1.0 - 0.5) < tol_z for p in planes)
    z_shift = (planes[0] / 2.0) if planes else None
    hall = LAYER_SETTING_PROVED.get(group)
    if hall is None:
        return LayerSetting(own, symbol, None, z_shift, z_ok, None, None, False)
    edge = float(np.linalg.norm(L[:2], axis=1).min())
    wanted = _flat(operators(hall))
    standard = has_operators(_flat(ops), wanted, symprec, edge)
    matrix = shift = None
    if not standard and own == group:
        try:
            P, p = np.array(_field(ds, "transformation_matrix"), dtype=float), np.array(_field(ds, "origin_shift"), dtype=float)
            Pn, pn = _layer_probe(group)
            M = np.rint(np.linalg.inv(Pn) @ P)
            s = np.linalg.inv(Pn) @ (p - pn)
            s[2] = 0.0
            if has_operators(_flat(_moved_ops(ops, M, s)), wanted, symprec, edge):
                matrix, shift = M.astype(int), s % 1.0
        except spglib_errors() + (np.linalg.LinAlgError,):  # no probe (a None dataset is a TypeError), a singular matrix
            matrix = shift = None
    return LayerSetting(own, symbol, standard, z_shift, z_ok, matrix, shift, True)


def rod_axis_on_origin(ops, tol=1e-4):
    """True when every operator that keeps the direction of x (a chain's axis) maps the line y = z = 0
    onto itself modulo the lattice: its translation has whole y and z parts. An operator about an axis a
    quarter cell away fails; one about y = z = 1/2 passes (the origin goes to a lattice point), which is
    why a chain there is found by its atoms, not by its operators."""
    for rot, tra in ops:
        if int(round(float(rot[1][0]))) or int(round(float(rot[2][0]))):
            continue
        if any(abs((float(tra[k]) + 0.5) % 1.0 - 0.5) > tol for k in (1, 2)):
            return False
    return True


# ------------------------------------------------------------------ the settings a tool can move a cell into
#: an unknown value of the setting tool, on every route (Transform Cell, ``mace build run``, MCP)
UNKNOWN_SETTING = "'standardize.setting' must be one of {valid}"
#: the other names D-9 accepts for an entry: the standard origin choice and the standard axes
_ALIASES = {"origin2": "2", "hexagonal": "H"}


def _standard_hall(number):
    """The entry a number means to CRYSTAL: origin choice 2, hexagonal axes, else the first."""
    return deck_hall(number, 2, False)


def setting_value(number, hall):
    """The shell-safe name of one entry of ``number``: ``standard``, ``origin1``, ``rhombohedral``, or spglib's
    choice code (``cab``, ``b2``, ``-a3``, ``1cab``)."""
    entry = [e for e in hall_settings(number) if e[0] == hall][0]
    if hall == _standard_hall(number):
        return "standard"
    return {"1": "origin1", "R": "rhombohedral"}.get(entry[1], entry[1])


def setting_name(number, hall):
    """An entry in words, without the mark of the standard one: "P b n m", "F d -3 m, origin choice 1",
    "R -3 c, rhombohedral axes"."""
    entry = [e for e in hall_settings(number) if e[0] == hall][0]
    choice, symbol = entry[1], entry[2]
    if choice in ("1", "2"):
        return "%s, origin choice %s" % (symbol, choice)
    if choice in ("H", "R"):
        return "%s, %s axes" % (symbol, "hexagonal" if choice == "H" else "rhombohedral")
    return symbol


def setting_label(number, hall):
    """An entry as a list shows it: "P n m a (standard)", "P b n m (cab)", "F d -3 m, origin choice 1"."""
    entry = [e for e in hall_settings(number) if e[0] == hall][0]
    name = setting_name(number, hall)
    if hall == _standard_hall(number):
        return name + " (standard)"
    if entry[1] and entry[1] not in ("1", "2", "H", "R"):
        return "%s (%s)" % (name, entry[1])
    return name


def setting_choices(number):
    """[(value, label, hall)]: every setting of ``number`` in the Hall table's order."""
    return [(setting_value(number, h), setting_label(number, h), h) for h, _c, _s, _hs in hall_settings(number)]


def target_hall(number, value):
    """The Hall entry ``value`` names for space group ``number`` (:func:`setting_value`'s names and the aliases
    ``origin2`` and ``hexagonal``); ValueError listing the valid names otherwise."""
    text = str(value if value not in (None, "") else "standard").strip()
    rows = setting_choices(number)
    for v, _label, hall in rows:
        if v == text:
            return hall
    alias = _ALIASES.get(text)
    if alias is not None:
        for hall, choice, _s, _hs in hall_settings(number):
            if choice == alias:
                return hall
    raise ValueError(UNKNOWN_SETTING.format(valid=", ".join(v for v, _l in setting_values(number))))


def setting_values(number):
    """[(value, label)]: every name :func:`target_hall` takes for ``number``, the aliases after the entries."""
    rows = [(v, label) for v, label, _h in setting_choices(number)]
    for alias, choice in _ALIASES.items():
        for hall, c, _s, _hs in hall_settings(number):
            if c == choice:
                rows.append((alias, setting_label(number, hall)))
    return rows
