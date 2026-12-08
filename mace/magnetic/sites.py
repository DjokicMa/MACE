"""Magnetic sites, starting moments, and which structures are asked about magnetic order (MAG-SPEC §3.1).

One table, ``ELEMENTS``, decides both which elements are magnetic by default and which structures get the
"Magnetic order" question, so the question is never asked about an element that would then get no moment. It is a
product default that a reviewer checked (round 233: accurate for solid-state and materials chemistry; accepted as
drafted in round 236). Its moments come from three rules for the ion's count of unpaired electrons (the spin-only
moment in μB), applied to the element's default ion:

- 3d (Sc to Zn): ``d = Z - 18 - n``, high spin: ``d`` if ``d <= 5`` else ``10 - d``; default ion M2+.
- 4d (Y to Cd) ``d = Z - 36 - n`` and 5d (Hf to Hg) ``d = Z - 68 - n``, low spin in an octahedral field: 0, 1, 2,
  3, 2, 1, 0, 1, 2, 1, 0 for d0 to d10; default ion M4+.
- 4f (La to Lu) ``f = Z - 54 - n`` and 5f (Ac to Lr) ``f = Z - 86 - n``: ``f`` if ``f <= 7`` else ``14 - f``;
  default ion M3+.

Each element of the table is one row: changing whether an element is listed, its default ion or its moment is a
one-line change of ``ELEMENTS`` (and of the test that spells the listed set out).

The sources of a site's starting moment, the first that applies: the user's value; the structure's own moments;
the file's oxidation number (listed elements only: an element out of the table is never turned on by its file,
rounds 233 and 236); MACE's table; otherwise not magnetic.

Standard library only, also at call time: an interactive question imports this module.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["ELEMENTS", "DEFAULT_MOMENT_MUB", "ion_moment", "SiteRow", "SiteTable", "sites", "asks", "symbol",
           "number"]

#: (symbol, block, listed, default ion charge, default moment in μB); ``listed`` = magnetic by default and asked
#: about. An element that is not listed has no default moment (None): the user can turn it on.
ELEMENTS: Tuple[Tuple[str, str, bool, int, Optional[int]], ...] = (
    # 3d: high-spin M2+
    ("Sc", "3d", False, 3, None),
    ("Ti", "3d", True, 2, 2),
    ("V", "3d", True, 2, 3),
    ("Cr", "3d", True, 2, 4),
    ("Mn", "3d", True, 2, 5),
    ("Fe", "3d", True, 2, 4),
    ("Co", "3d", True, 2, 3),
    ("Ni", "3d", True, 2, 2),
    ("Cu", "3d", True, 2, 1),
    ("Zn", "3d", False, 2, None),
    # 4d: low-spin M4+
    ("Y", "4d", False, 3, None),
    ("Zr", "4d", False, 4, None),
    ("Nb", "4d", False, 5, None),
    ("Mo", "4d", True, 4, 2),
    ("Tc", "4d", True, 4, 3),
    ("Ru", "4d", True, 4, 2),
    ("Rh", "4d", True, 4, 1),
    ("Pd", "4d", False, 2, None),
    ("Ag", "4d", False, 1, None),
    ("Cd", "4d", False, 2, None),
    # 5d: low-spin M4+
    ("Hf", "5d", False, 4, None),
    ("Ta", "5d", False, 5, None),
    ("W", "5d", False, 6, None),
    ("Re", "5d", True, 4, 3),
    ("Os", "5d", True, 4, 2),
    ("Ir", "5d", True, 4, 1),
    ("Pt", "5d", False, 2, None),
    ("Au", "5d", False, 1, None),
    ("Hg", "5d", False, 2, None),
    # 4f: M3+
    ("La", "4f", False, 3, None),
    ("Ce", "4f", True, 3, 1),
    ("Pr", "4f", True, 3, 2),
    ("Nd", "4f", True, 3, 3),
    ("Pm", "4f", True, 3, 4),
    ("Sm", "4f", True, 3, 5),
    ("Eu", "4f", True, 3, 6),
    ("Gd", "4f", True, 3, 7),
    ("Tb", "4f", True, 3, 6),
    ("Dy", "4f", True, 3, 5),
    ("Ho", "4f", True, 3, 4),
    ("Er", "4f", True, 3, 3),
    ("Tm", "4f", True, 3, 2),
    ("Yb", "4f", True, 3, 1),
    ("Lu", "4f", False, 3, None),
    # 5f: M3+
    ("Ac", "5f", False, 3, None),
    ("Th", "5f", False, 4, None),
    ("Pa", "5f", False, 5, None),
    ("U", "5f", True, 3, 3),
    ("Np", "5f", True, 3, 4),
    ("Pu", "5f", True, 3, 5),
    ("Am", "5f", True, 3, 6),
    ("Cm", "5f", True, 3, 7),
    ("Bk", "5f", False, 3, None),
    ("Cf", "5f", False, 3, None),
    ("Es", "5f", False, 3, None),
    ("Fm", "5f", False, 3, None),
    ("Md", "5f", False, 3, None),
    ("No", "5f", False, 3, None),
    ("Lr", "5f", False, 3, None),
)

#: μB: the starting moment of every listed element (its default ion's spin-only moment)
DEFAULT_MOMENT_MUB: Dict[str, int] = {row[0]: row[4] for row in ELEMENTS if row[2]}

_ROW = {row[0]: row for row in ELEMENTS}
#: the core count subtracted from Z per block (the formulas above)
_CORE = {"3d": 18, "4d": 36, "5d": 68, "4f": 54, "5f": 86}
_LOW_SPIN = (0, 1, 2, 3, 2, 1, 0, 1, 2, 1, 0)        # d0 ... d10, octahedral low spin
_SPIN_WORD = {"3d": "high-spin ", "4d": "low-spin ", "5d": "low-spin ", "4f": "", "5f": ""}

_SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y "
    "Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os "
    "Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh "
    "Fl Mc Lv Ts Og").split()
_NUMBERS = {s: z for z, s in enumerate(_SYMBOLS) if z}

SOURCE_YOURS = "yours"
SOURCE_FILE = "the file's moments"
SOURCE_OXIDATION = "the file's oxidation number: {ion}"
SOURCE_TABLE = "MACE's table: {ion}"
SOURCE_TABLE_OFF = "MACE's table: not magnetic by default"
SOURCE_NONE = "not magnetic"
#: μB: a starting moment the user turns on without a value
TURNED_ON_MUB = 1.0


def symbol(z: int) -> str:
    """The element symbol of atomic number ``z``."""
    return _SYMBOLS[int(z)]


def number(sym: str) -> int:
    """The atomic number of element ``sym``."""
    return _NUMBERS[sym]


def _known() -> float:
    from mace.core.structure import MOMENT_KNOWN_MUB      # a standard-library module
    return MOMENT_KNOWN_MUB


def _positive_int(x: Any) -> bool:
    return type(x) is int and x > 0


def ion_moment(sym: str, charge: Any) -> Optional[int]:
    """Unpaired electrons (the spin-only moment, μB) of the ion ``sym`` with charge ``+charge`` by the module's three
    rules; None for an element outside the 3d, 4d, 5d, 4f and 5f rows or a charge that is not a positive integer."""
    row = _ROW.get(sym)
    if row is None or not _positive_int(charge):
        return None
    block = row[1]
    count = _NUMBERS[sym] - _CORE[block] - charge
    if block == "3d":
        d = min(max(count, 0), 10)
        return d if d <= 5 else 10 - d
    if block in ("4d", "5d"):
        return _LOW_SPIN[min(max(count, 0), 10)]
    f = min(max(count, 0), 14)
    return f if f <= 7 else 14 - f


def _ion_text(sym: str, charge: int) -> str:
    return "%s%s%s+" % (_SPIN_WORD[_ROW[sym][1]], sym, "" if charge == 1 else str(charge))


@dataclasses.dataclass(frozen=True)
class SiteRow:
    """One row of the starting moments: an element (``label`` None) or one site label of it; ``atoms`` are 1-based
    atom numbers; ``moment`` in μB, >= 0."""
    element: str
    label: Optional[str]
    atoms: Tuple[int, ...]
    magnetic: bool
    moment: float
    source: str


@dataclasses.dataclass(frozen=True)
class SiteTable:
    """The rows and, per atom of the structure, its number and its starting moment (0 when not magnetic)."""
    rows: Tuple[SiteRow, ...]
    numbers: Tuple[int, ...]
    moments: Tuple[float, ...]

    def marks(self) -> Tuple[Tuple[int, float], ...]:
        """The mark ``(Z, μ)`` of every atom: μ rounded to 0.01 μB, 0 when the atom is not magnetic."""
        return tuple((int(z), round(m, 2) + 0.0) for z, m in zip(self.numbers, self.moments))

    def magnetic_atoms(self) -> Tuple[int, ...]:
        """0-based indices of the atoms with a starting moment."""
        return tuple(i for i, m in enumerate(self.moments) if m > 0)


def _oxidation_of(oxidation: Optional[Mapping[str, Any]], sym: str, label: Optional[str], k: int) -> Any:
    """The oxidation value of the k-th atom of element ``sym`` (its label's int first, then the element's tuple)."""
    if not oxidation:
        return None
    if label is not None and label in oxidation and type(oxidation[label]) is int:
        return oxidation[label]
    values = oxidation.get(sym)
    if isinstance(values, (tuple, list)) and k < len(values):
        return values[k]
    return None


def _user_value(moments: Optional[Mapping[Any, Any]], i: int, sym: str, label: Optional[str]):
    """(found, value) of the user's value for atom i: an atom number (1-based) wins over a site label, a label over
    an element."""
    if not moments:
        return False, None
    for key in (i + 1, label, sym):
        if key is not None and key in moments and not (type(key) is bool):
            return True, moments[key]
    return False, None


def _per_atom(structure, moments, oxidation) -> List[Tuple[bool, float, str]]:
    """(magnetic, moment, source) per atom by the five sources (the module docstring)."""
    known = _known()
    numbers = [int(z) for z in structure.numbers]
    labels = list(structure.labels) if structure.labels else [None] * len(numbers)
    mags = list(structure.magmoms) if structure.magmoms else []
    counter: Dict[str, int] = {}
    with_file = set()
    if mags:
        for z, m in zip(numbers, mags):
            if abs(m) >= known:
                with_file.add(z)
    out = []
    for i, z in enumerate(numbers):
        sym = symbol(z)
        k = counter.get(sym, 0)
        counter[sym] = k + 1
        found, value = _user_value(moments, i, sym, labels[i])
        if found:
            if value is None or value is True:
                size = TURNED_ON_MUB
            elif value is False:
                size = 0.0
            else:
                size = abs(float(value))
            out.append((size > 0, size, SOURCE_YOURS))
            continue
        if z in with_file:
            out.append((None, 0.0, SOURCE_FILE))          # filled below: the mean over the atom's group
            continue
        row = _ROW.get(sym)
        ox = _oxidation_of(oxidation, sym, labels[i], k)
        if row is not None and row[2] and _positive_int(ox):
            size = float(ion_moment(sym, ox))
            out.append((size > 0, size, SOURCE_OXIDATION.format(ion=_ion_text(sym, ox))))
            continue
        if row is not None and row[2]:
            out.append((True, float(row[4]), SOURCE_TABLE.format(ion=_ion_text(sym, row[3]))))
        elif row is not None:
            out.append((False, 0.0, SOURCE_TABLE_OFF))
        else:
            out.append((False, 0.0, SOURCE_NONE))
    # the file's moments: the mean of |m| over the known atoms of the atom's label (or element) group
    groups: Dict[Tuple[int, Any], List[int]] = {}
    for i, (magnetic, _, source) in enumerate(out):
        if magnetic is None:
            groups.setdefault((numbers[i], labels[i]), []).append(i)
    for members in groups.values():
        values = [abs(mags[i]) for i in members if abs(mags[i]) >= known]
        size = sum(values) / len(values) if values else 0.0
        for i in members:
            out[i] = (size > 0, size, SOURCE_FILE)
    return out


def sites(structure, moments: Optional[Mapping[Any, Any]] = None, *,
          oxidation: Optional[Mapping[str, Any]] = None) -> SiteTable:
    """The starting moments: one row per element, split per site label (or per atom when the labels do not tell
    them apart) where the values differ within an element. ``moments`` maps an element symbol, a site label or a
    1-based atom number to μB (0 turns it off; None or True turns it on at 1 μB; the sign is ignored here).
    ``oxidation``: an element symbol -> the tuple of the values the file gives its atoms (an int, or None), a site
    label -> its int (MAG-b's reader)."""
    per = _per_atom(structure, moments, oxidation)
    numbers = tuple(int(z) for z in structure.numbers)
    labels = list(structure.labels) if structure.labels else [None] * len(numbers)
    rows: List[SiteRow] = []
    order: List[str] = []
    by_element: Dict[str, List[int]] = {}
    for i, z in enumerate(numbers):
        sym = symbol(z)
        if sym not in by_element:
            order.append(sym)
            by_element[sym] = []
        by_element[sym].append(i)
    for sym in order:
        atoms = by_element[sym]
        values = [per[i] for i in atoms]
        if all(v == values[0] for v in values):
            rows.append(_row(sym, None, atoms, values[0]))
            continue
        by_label: Dict[Any, List[int]] = {}
        label_order: List[Any] = []
        for i in atoms:
            if labels[i] not in by_label:
                label_order.append(labels[i])
                by_label[labels[i]] = []
            by_label[labels[i]].append(i)
        for label in label_order:
            members = by_label[label]
            if label is not None and all(per[i] == per[members[0]] for i in members):
                rows.append(_row(sym, label, members, per[members[0]]))
            else:
                for i in members:
                    rows.append(_row(sym, labels[i] if labels[i] is not None else "%s%d" % (sym, i + 1), [i],
                                     per[i]))
    moments_out = tuple(float(v[1]) if v[0] else 0.0 for v in per)
    return SiteTable(tuple(rows), numbers, moments_out)


def _row(sym: str, label: Optional[str], atoms: Sequence[int], value: Tuple[bool, float, str]) -> SiteRow:
    magnetic, size, source = value
    return SiteRow(sym, label, tuple(i + 1 for i in atoms), bool(magnetic), float(size) if magnetic else 0.0,
                   source)


def asks(structure, oxidation: Optional[Mapping[str, Any]] = None) -> List[str]:
    """The elements, in order of first appearance, that the "Magnetic order" question is asked about: those with an
    atom whose own moment is at least ``MOMENT_KNOWN_MUB``, and the listed ones that the file's oxidation numbers do
    not exclude. An element is excluded only when every one of its atoms has a positive integer oxidation number and
    ``ion_moment`` is 0 for each; 0 or below, a non-integer value and an element given only in part never exclude."""
    known = _known()
    numbers = [int(z) for z in structure.numbers]
    labels = list(structure.labels) if structure.labels else [None] * len(numbers)
    mags = list(structure.magmoms) if structure.magmoms else []
    out: List[str] = []
    counter: Dict[str, int] = {}
    with_moment = set()
    zero_ion: Dict[str, bool] = {}
    for i, z in enumerate(numbers):
        sym = symbol(z)
        k = counter.get(sym, 0)
        counter[sym] = k + 1
        if sym not in out and sym not in zero_ion:
            out.append(sym)
        if mags and abs(mags[i]) >= known:
            with_moment.add(sym)
        ox = _oxidation_of(oxidation, sym, labels[i], k)
        excluded = _positive_int(ox) and ion_moment(sym, ox) == 0
        zero_ion[sym] = zero_ion.get(sym, True) and bool(excluded)
    result = []
    for sym in out:
        if sym in with_moment:
            result.append(sym)
            continue
        row = _ROW.get(sym)
        if row is not None and row[2] and not zero_ion.get(sym, False):
            result.append(sym)
    return result
