"""Site labels and magnetic order from CIF files, one reader for every code.

:func:`site_labels` gives each atom ASE expands from a CIF the ``_atom_site_label`` of the asymmetric-unit row it
came from, so a code can take a value per site ("Ni1=0.6, Ni2=-0.6" sets an antiferromagnet): QE's moment flags
(``mace.codes.cli._read_cif``) read it.

:func:`read_mcif` reads a magnetic CIF (magCIF, ``.mcif``; IUCr magCIF dictionary): the cell, the ``_atom_site``
rows, their moments (``_atom_site_moment.label``/``.crystalaxis_x|y|z``, or the older ``_atom_site_moment_label``
spellings) and the magnetic operations with their time reversal (``_space_group_symop_magn_operation.xyz`` and
``_space_group_symop_magn_centering.xyz``, or ``_space_group_symop.magn_operation_xyz``/``magn_centering_xyz``),
through MACE's own CIF 1.1 tokenizer (stdlib only: tags, ``loop_``, quoted strings, ``;`` text fields). Each
operation (W, t, theta) and centering moves a site to W r + t (mod 1) and its axial moment to theta det(W) W m (m in
the lattice basis; magCIF gives its components in muB along the unit vectors of a, b and c). Collinear moments only:
each site's moment is its signed size along the first nonzero moment.
"""

import math
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

#: CIF placeholders for a value that is not given (``?``) or does not apply (``.``)
_PLACEHOLDERS = ("?", ".")


def _last_block(path: Path) -> Any:
    """The data block ``mace.utils.cif_symbols.read_cif`` reads atoms from: the last one with a structure."""
    from ase.io.cif import parse_cif
    from mace.utils.cif_symbols import normalize_block
    blocks = [normalize_block(b) for b in parse_cif(str(path))]
    blocks = [b for b in blocks if b.has_structure()]
    return blocks[-1] if blocks else None


def _element(token: Any) -> Optional[str]:
    from mace.utils.cif_symbols import element_symbol
    el = element_symbol(token)
    return "H" if el == "D" else el


def site_labels(path: Path, atoms: Any) -> Optional[List[str]]:
    """The site label of each atom of ``atoms`` (as ``read_cif`` expanded the CIF ``path``): the block's
    ``_atom_site_label`` of the row each atom came from (ASE's ``spacegroup_kinds``), or row for row when the CIF
    lists every atom and ASE gives no kinds. None when the CIF has no labels, a label is a placeholder or names two
    elements, or the rows do not match the atoms (a label is then never guessed)."""
    try:
        block = _last_block(Path(path))
        rows = block.get("_atom_site_label") if block is not None else None
        types = block.get("_atom_site_type_symbol") if block is not None else None
    except Exception:  # boundary: a CIF ASE cannot parse again has no labels here (its reader already raised)
        return None
    if not isinstance(rows, list) or not rows:
        return None
    labels = [str(x).strip() for x in rows]
    elements = [_element(t) for t in (types if isinstance(types, list) and len(types) == len(labels) else labels)]
    if any(not lab or lab in _PLACEHOLDERS for lab in labels) or None in elements:
        return None
    element_of = {}
    for lab, el in zip(labels, elements):
        if element_of.setdefault(lab, el) != el:
            return None                      # one label, two elements: no site can be named by it
    kinds = atoms.arrays.get("spacegroup_kinds") if hasattr(atoms, "arrays") else None
    if kinds is not None:
        index = [int(k) for k in kinds]
    elif len(labels) == len(atoms):
        index = list(range(len(labels)))
    else:
        return None
    symbols = atoms.get_chemical_symbols()
    if len(index) != len(symbols) or any(not 0 <= k < len(labels) or elements[k] != sym
                                         for k, sym in zip(index, symbols)):
        return None
    return [labels[k] for k in index]


# --- magnetic CIF ---------------------------------------------------------------------------------------------------

#: fractional distance under which two expanded sites are one (their moments must then agree)
SAME_SITE = 1e-4
#: degrees: a nonzero moment further than this from the moment axis is not collinear
COLLINEAR_DEG = 1.0
#: muB: a moment component difference under which two images of one site agree; a moment below it is none
MOMENT_TOL = 1e-3
NONCOLLINEAR = "{name}: its moments are not collinear (within 1°); MACE sets collinear spins only"
INCOMMENSURATE = ("{name}: an incommensurate magnetic structure (a propagation vector or Fourier moments) has no "
                  "one cell to write")
PARTIAL = "{name}: site {label} is partly occupied ({occ}); a magnetic CIF is read with full sites only"
DISAGREE = "{name}: its symmetry operations give site {label} two different moments"
NO_STRUCTURE = "{name}: no data block with a cell and _atom_site rows"
BAD_VALUE = "{name}: {tag} {value!r} is not a number"
BAD_OPERATION = "{name}: {op!r} is not a magnetic symmetry operation (x,y,z,+1)"
UNKNOWN_MOMENT = "{name}: a moment names the site {label}, which _atom_site does not list"


class McifError(ValueError):
    """A magnetic CIF MACE does not read; the message names the file and the reason."""


class MagneticCell(NamedTuple):
    """A magnetic CIF expanded to its cell: ``cellpar`` (a, b, c in Å, alpha, beta, gamma in degrees), and per atom its
    symbol, fractional position, ``_atom_site_label`` and signed moment (muB) along ``axis`` (a Cartesian unit vector
    in the frame with a along x and b in the xy plane; None when no site has a moment)."""
    cellpar: Tuple[float, float, float, float, float, float]
    symbols: List[str]
    fractions: List[Tuple[float, float, float]]
    labels: List[str]
    moments: List[float]
    axis: Optional[Tuple[float, float, float]]


def _tokens(text: str) -> List[str]:
    """The CIF 1.1 tokens of ``text``: comments dropped, quotes and ``;`` text fields taken whole."""
    out: List[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            body = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                body.append(lines[i])
                i += 1
            out.append("\n".join(body).strip())
            i += 1
            continue
        j, n = 0, len(line)
        while j < n:
            c = line[j]
            if c.isspace():
                j += 1
            elif c == "#":
                break
            elif c in "'\"":
                k = j + 1
                while k < n and not (line[k] == c and (k + 1 == n or line[k + 1].isspace())):
                    k += 1
                out.append(line[j + 1:k])
                j = k + 1
            else:
                k = j
                while k < n and not line[k].isspace():
                    k += 1
                out.append(line[j:k])
                j = k
        i += 1
    return out


def _tag(token: str) -> str:
    """A tag in one spelling: lower case, ``.`` as ``_`` (``_atom_site_moment.label`` = ``_atom_site_moment_label``)."""
    return token.lower().replace(".", "_")


def parse(text: str) -> List[Tuple[str, Dict[str, List[str]]]]:
    """``[(block name, {tag: values})]`` of a CIF text: a loop's tags each with its column, a single tag with one
    value; tags in ``_tag``'s spelling."""
    blocks: List[Tuple[str, Dict[str, List[str]]]] = []
    tags: Dict[str, List[str]] = {}
    toks = _tokens(text)
    i = 0
    while i < len(toks):
        t = toks[i]
        low = t.lower()
        if low.startswith("data_"):
            tags = {}
            blocks.append((t[5:], tags))
            i += 1
        elif low == "loop_":
            names = []
            i += 1
            while i < len(toks) and toks[i].startswith("_"):
                names.append(_tag(toks[i]))
                i += 1
            values = []
            while i < len(toks) and not toks[i].startswith("_") and toks[i].lower() != "loop_" \
                    and not toks[i].lower().startswith(("data_", "save_")):
                values.append(toks[i])
                i += 1
            for k, name in enumerate(names):
                tags[name] = values[k::len(names)] if names else []
        elif t.startswith("_"):
            tags[_tag(t)] = [toks[i + 1]] if i + 1 < len(toks) else []
            i += 2
        else:
            i += 1
    return blocks


#: what editors and old programs leave after the last row of a complete file
_AFTER_THE_END = ("~", "\x1a", "end", "stop_")


def loops(text: str):
    """(tags, number of values, whether the file ends with it) of every loop of a CIF text, in order. Words of
    ``_AFTER_THE_END`` after the last full row of the file are no values."""
    toks = _tokens(text)
    i = 0
    while i < len(toks):
        if toks[i].lower() != "loop_":
            i += 1
            continue
        i += 1
        names, count = [], 0
        while i < len(toks) and toks[i].startswith("_"):
            names.append(_tag(toks[i]))
            i += 1
        while i < len(toks) and not toks[i].startswith("_") and toks[i].lower() != "loop_" \
                and not toks[i].lower().startswith(("data_", "save_")):
            count += 1
            i += 1
        if i >= len(toks) and names and count % len(names):
            stray = 0
            while stray < count and toks[-1 - stray].lower() in _AFTER_THE_END:
                stray += 1
            if (count - stray) % len(names) == 0:
                count -= stray
        yield names, count, i >= len(toks)


def _number(name: str, tag: str, value: str) -> float:
    try:
        number = float(re.sub(r"\(\d+\)$", "", value.strip()))
    except ValueError:
        number = float("nan")
    if not math.isfinite(number):
        raise McifError(BAD_VALUE.format(name=name, tag=tag, value=value))
    return number


_TERM = re.compile(r"([+-]?)(\d*\.?\d+(?:/\d*\.?\d+)?)?\*?([xyz])?")


def _fraction(text: str) -> float:
    if "/" in text:
        a, b = text.split("/")
        return float(a) / float(b)
    return float(text)


def operation(text: str, name: str = "") -> Tuple[Tuple[Tuple[int, int, int], ...], Tuple[float, float, float], int]:
    """``(W, t, theta)`` of a magnetic operation ``x,y,z,+1`` (``W`` the rows acting on fractional coordinates)."""
    parts = [p.strip().lower() for p in text.split(",")]
    if len(parts) != 4 or parts[3] not in ("+1", "1", "-1"):
        raise McifError(BAD_OPERATION.format(name=name, op=text))
    rows, shift = [], []
    for comp in parts[:3]:
        row, t = [0, 0, 0], 0.0
        for m in _TERM.finditer(comp.replace(" ", "")):
            if not m.group(0):
                continue
            sign = -1.0 if m.group(1) == "-" else 1.0
            if m.group(3):
                row["xyz".index(m.group(3))] += int(sign * (_fraction(m.group(2)) if m.group(2) else 1.0))
            elif m.group(2):
                t += sign * _fraction(m.group(2))
            else:
                raise McifError(BAD_OPERATION.format(name=name, op=text))
        rows.append(tuple(row))
        shift.append(t)
    return tuple(rows), tuple(shift), -1 if parts[3] == "-1" else 1


def lattice(cellpar: Sequence[float]) -> List[Tuple[float, float, float]]:
    """Cell rows (Å) of ``cellpar``: a along x, b in the xy plane (ASE's ``cellpar_to_cell`` frame)."""
    a, b, c, al, be, ga = cellpar
    ca, cb, cg = (math.cos(math.radians(x)) for x in (al, be, ga))
    sg = math.sin(math.radians(ga))
    if abs(ga - 90.0) < 1e-12:
        cg, sg = 0.0, 1.0
    if abs(al - 90.0) < 1e-12:
        ca = 0.0
    if abs(be - 90.0) < 1e-12:
        cb = 0.0
    cy = (ca - cb * cg) / sg
    return [(a, 0.0, 0.0), (b * cg, b * sg, 0.0), (c * cb, c * cy, c * math.sqrt(max(0.0, 1.0 - cb * cb - cy * cy)))]


def _det(w) -> int:
    return (w[0][0] * (w[1][1] * w[2][2] - w[1][2] * w[2][1]) - w[0][1] * (w[1][0] * w[2][2] - w[1][2] * w[2][0])
            + w[0][2] * (w[1][0] * w[2][1] - w[1][1] * w[2][0]))


def _apply(w, v) -> Tuple[float, float, float]:
    return tuple(sum(w[i][k] * v[k] for k in range(3)) for i in range(3))


def _wrap(f: Sequence[float]) -> Tuple[float, float, float]:
    out = []
    for x in f:
        x = x % 1.0
        out.append(0.0 if x < 1e-9 or 1.0 - x < 1e-9 else x)
    return tuple(out)


def _near(f: Sequence[float], g: Sequence[float]) -> bool:
    return all(min(abs(a - b), 1.0 - abs(a - b)) < SAME_SITE for a, b in zip(f, g))


def _symbol(token: str) -> Optional[str]:
    """``cif_symbols.element_symbol``'s rule without ASE (so the reader runs where ASE is absent): the first run of
    letters, its first two capitalized when they are an element, else its first; deuterium as H."""
    from mace.utils.formula import ELEMENTS
    m = re.search(r"[A-Za-z]+", str(token))
    if not m:
        return None
    letters = m.group(0)
    two = letters[:2].capitalize()
    if len(two) == 2 and two in ELEMENTS:
        return two
    one = letters[0].upper()
    return "H" if one == "D" else one if one in ELEMENTS else None


def _block(name: str, text: str) -> Dict[str, List[str]]:
    for _, tags in reversed(parse(text)):
        if "_atom_site_fract_x" in tags and "_cell_length_a" in tags:
            return tags
    raise McifError(NO_STRUCTURE.format(name=name))


def read_mcif(path: Path, warn=None) -> MagneticCell:
    """The magnetic CIF ``path`` expanded to its cell (module docstring); raises ``McifError`` with the reason for a
    file MACE does not read (incommensurate, partly occupied, noncollinear, cut short, or not a magnetic CIF).
    ``warn``: who gets the line about missing atoms (default: the CIF reader's notes)."""
    path = Path(path)
    name = path.name
    from mace.utils import cif_symbols
    try:
        cif_symbols.check_rows(path)
    except cif_symbols.CutShort as exc:
        raise McifError("%s: %s" % (name, exc)) from None
    tags = _block(name, path.read_text(encoding="utf-8", errors="replace"))
    if any(t.startswith(("_cell_wave_vector", "_atom_site_moment_fourier", "_atom_site_fourier_wave_vector",
                         "_space_group_symop_magn_ssg")) for t in tags):
        raise McifError(INCOMMENSURATE.format(name=name))
    cellpar = tuple(_number(name, t, tags[t][0]) for t in (
        "_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha", "_cell_angle_beta",
        "_cell_angle_gamma"))
    labels = tags.get("_atom_site_label") or []
    xs, ys, zs = (tags.get("_atom_site_fract_" + k) or [] for k in "xyz")
    types = tags.get("_atom_site_type_symbol") or labels
    occ = tags.get("_atom_site_occupancy") or ["1"] * len(xs)
    if not labels:
        labels = ["%s%d" % (_symbol(t) or "X", i + 1) for i, t in enumerate(types)]
    if not (len(labels) == len(xs) == len(ys) == len(zs) == len(types) == len(occ)) or not labels:
        raise McifError(NO_STRUCTURE.format(name=name))
    for lab, o in zip(labels, occ):
        if o not in ("?", ".") and abs(_number(name, "_atom_site_occupancy", o) - 1.0) > 1e-6:
            raise McifError(PARTIAL.format(name=name, label=lab, occ=o))
    moments: Dict[str, Tuple[float, float, float]] = {}
    mlab = tags.get("_atom_site_moment_label") or []
    comps = [tags.get("_atom_site_moment_crystalaxis_" + k) or [] for k in "xyz"]
    for i, lab in enumerate(mlab):
        if lab not in labels:
            raise McifError(UNKNOWN_MOMENT.format(name=name, label=lab))
        moments[lab] = tuple(_number(name, "_atom_site_moment.crystalaxis", comps[k][i]) for k in range(3))
    ops = [operation(o, name) for o in (tags.get("_space_group_symop_magn_operation_xyz") or ["x,y,z,+1"])]
    cents = [operation(o, name) for o in (tags.get("_space_group_symop_magn_centering_xyz") or ["x,y,z,+1"])]
    rows = lattice(cellpar)
    lengths = [math.sqrt(sum(x * x for x in r)) for r in rows]
    sites: List[Tuple[str, str, Tuple[float, float, float], Tuple[float, float, float]]] = []
    for lab, typ, x, y, z in zip(labels, types, xs, ys, zs):
        el = _symbol(typ)
        if el is None:
            raise McifError(NO_STRUCTURE.format(name=name))
        r = tuple(_number(name, "_atom_site_fract", v) for v in (x, y, z))
        mu = moments.get(lab, (0.0, 0.0, 0.0))
        n = tuple(mu[k] / lengths[k] for k in range(3))        # the moment in the lattice basis
        for w, t, theta in ops:
            for _, tc, theta_c in cents:
                f = _wrap(tuple(p + q + s for p, q, s in zip(_apply(w, r), t, tc)))
                m = tuple(theta * theta_c * _det(w) * c for c in _apply(w, n))
                cart = tuple(sum(m[k] * rows[k][j] for k in range(3)) for j in range(3))
                hit = next((s for s in sites if _near(s[2], f)), None)
                if hit is None:
                    sites.append((el, lab, f, cart))
                elif any(abs(a - b) > MOMENT_TOL for a, b in zip(hit[3], cart)) or hit[0] != el:
                    raise McifError(DISAGREE.format(name=name, label=lab))
    found: Dict[str, float] = {}
    for site in sites:
        found[site[0]] = found.get(site[0], 0.0) + 1.0
    said = [(tags.get(t) or [None])[0] for t in ("_chemical_formula_sum", "_cell_formula_units_z")]
    line = (cif_symbols.missing_atoms(name, *said, found, multiple=True) or
            cif_symbols.missing_hydrogen(name, *said, found, multiple=True))
    if line:
        (warn or cif_symbols._say)(line)
    axis = None
    signed = []
    for el, lab, f, m in sites:
        size = math.sqrt(sum(v * v for v in m))
        if size < MOMENT_TOL:
            signed.append(0.0)
            continue
        if axis is None:
            axis = tuple(v / size for v in m)
        along = sum(a * b for a, b in zip(axis, m))
        if abs(along) < size * math.cos(math.radians(COLLINEAR_DEG)):
            raise McifError(NONCOLLINEAR.format(name=name))
        signed.append(along)
    return MagneticCell(cellpar, [s[0] for s in sites], [s[2] for s in sites], [s[1] for s in sites], signed, axis)


# --- the magnetic CIF writer and the oxidation numbers (MAG-SPEC §3.7, §3.1) ---------------------------------------

#: decimals written: cell lengths and angles, fractional positions, moments (muB)
CELL_DECIMALS = 10
FRACTION_DECIMALS = 12
MOMENT_DECIMALS = 4
TWO_MOMENTS = "the label {label} is given two different moments ({a} and {b} muB)"


def _fixed(value: float, decimals: int) -> str:
    """``value`` with ``decimals`` decimals, never as a negative zero."""
    text = "%.*f" % (decimals, float(value))
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def write_mcif(path: Optional[Path], cellpar: Sequence[float], symbols: Sequence[str],
               fractions: Sequence[Sequence[float]], labels: Sequence[str], moments: Sequence[float], *,
               header: Sequence[str] = ()) -> str:
    """The magnetic CIF of one cell in P1 (the one operation ``x,y,z,+1``): one ``_atom_site`` row per atom with
    its label, and each nonzero moment (muB, signed) along c (``_atom_site_moment.crystalaxis_z``; the axis is a
    convention: MACE is collinear). Cell lengths and angles have 10 decimals, fractions 12, moments 4; one ``#``
    line per ``header`` entry; LF line ends. ``read_mcif`` of the file gives the cell back (it takes the first
    magnetic site as positive, so a pattern that starts down is read flipped). Returns the text and writes it to
    ``path`` when ``path`` is not None."""
    n = len(symbols)
    if not n or not (len(fractions) == len(labels) == len(moments) == n) or len(cellpar) != 6:
        raise ValueError("write_mcif needs six cell parameters and one fraction, label and moment per atom")
    given: Dict[str, str] = {}
    for lab, m in zip(labels, moments):
        text = _fixed(m, MOMENT_DECIMALS)
        if given.setdefault(str(lab), text) != text:
            raise ValueError(TWO_MOMENTS.format(label=lab, a=given[str(lab)], b=text))
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(path).stem) if path is not None else "magnetic"
    out = ["# " + " ".join(str(h).split()) for h in header]
    out.append("data_" + (name or "magnetic"))
    for tag, value in zip(("_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha",
                           "_cell_angle_beta", "_cell_angle_gamma"), cellpar):
        out.append("%-18s %s" % (tag, _fixed(value, CELL_DECIMALS)))
    out += ["_space_group_magn.number_BNS 1.1", "_space_group_magn.name_BNS 'P 1'",
            "loop_", "_space_group_symop_magn_operation.xyz", "x,y,z,+1",
            "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
            "_atom_site_fract_z"]
    for sym, f, lab in zip(symbols, fractions, labels):
        out.append(" ".join([str(lab), str(sym)] + [_fixed(x, FRACTION_DECIMALS) for x in f]))
    rows = [(str(lab), _fixed(m, MOMENT_DECIMALS)) for lab, m in zip(labels, moments)
            if float(_fixed(m, MOMENT_DECIMALS)) != 0.0]
    if rows:
        out += ["loop_", "_atom_site_moment.label", "_atom_site_moment.crystalaxis_x",
                "_atom_site_moment.crystalaxis_y", "_atom_site_moment.crystalaxis_z"]
        zero = _fixed(0.0, MOMENT_DECIMALS)
        out += ["%s %s %s %s" % (lab, zero, zero, m) for lab, m in rows]
    text = "\n".join(out) + "\n"
    if path is not None:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return text


#: a charge in a type symbol: "Fe3+", "O2-", "Cu1+", "Cu+", "Fe+3", "Fe2.5+"
_CHARGE = re.compile(r"^[A-Za-z]+(?:(\d+(?:\.\d+)?)?([+-])|([+-])(\d+(?:\.\d+)?)?)$")


def _charge(token: Any) -> Any:
    """(found, value) of the charge a type symbol carries: an int, or None for a non-integer one."""
    m = _CHARGE.match(str(token).strip())
    if not m:
        return False, None
    digits = m.group(1) if m.group(2) else m.group(4)
    sign = m.group(2) or m.group(3)
    return True, _integer(("-" if sign == "-" else "") + (digits or "1"))


def _integer(text: Any) -> Optional[int]:
    """``text`` as an int when it is an integer value (``3``, ``+3``, ``3.0``), else None."""
    try:
        value = float(re.sub(r"\(\d+\)$", "", str(text).strip()))
    except ValueError:
        return None
    return int(value) if math.isfinite(value) and value == int(value) else None


def oxidation_numbers(path: Path) -> Dict[str, Any]:
    """The oxidation numbers a CIF gives its atoms (MAG-SPEC §3.1), from ``_atom_type_oxidation_number`` (with
    ``_atom_type_symbol``) and from a charge in ``_atom_site_type_symbol`` (``Fe3+``, ``O2-``, ``Fe+3``), in the
    block ``read_cif`` reads atoms from. Keys: each element symbol -> the tuple of its atoms' values in atom order
    (an ``int``, or None for an atom whose value is missing or not an integer, and for every atom of an element
    whose two sources disagree); each site label -> its ``int`` (labels without one are left out). ``{}`` for a
    file without either source (or one ASE cannot read)."""
    try:
        block = _last_block(Path(path))
        if block is None:
            return {}
        site_types = block.get("_atom_site_type_symbol")
        site_labels_ = block.get("_atom_site_label")
        type_symbols = block.get("_atom_type_symbol")
        type_numbers = block.get("_atom_type_oxidation_number")
    except Exception:  # boundary: a file ASE cannot read gives no oxidation numbers (its reader raises elsewhere)
        return {}
    rows = site_types if isinstance(site_types, list) else site_labels_
    if not isinstance(rows, list) or not rows:
        return {}
    labels = [str(x).strip() for x in site_labels_] if isinstance(site_labels_, list) and \
        len(site_labels_) == len(rows) else [None] * len(rows)
    table: Dict[str, Optional[int]] = {}
    if isinstance(type_symbols, list) and isinstance(type_numbers, list) and len(type_symbols) == len(type_numbers):
        table = {str(s).strip(): _integer(v) for s, v in zip(type_symbols, type_numbers)}
    from_types = isinstance(site_types, list)
    charges = [_charge(t) if from_types else (False, None) for t in rows]
    if not table and not any(found for found, _ in charges):
        return {}
    elements = [_element(t) for t in rows]
    values: List[Optional[int]] = []
    disagree = set()
    for el, t, (found, charge) in zip(elements, rows, charges):
        listed = str(t).strip() in table if from_types else False
        a = table.get(str(t).strip()) if listed else None
        if listed and found and a != charge:
            disagree.add(el)
        values.append(a if listed else charge if found else None)
    values = [None if el in disagree else v for el, v in zip(elements, values)]
    order = _atom_rows(block, len(rows))
    out: Dict[str, Any] = {}
    for k in order:
        if elements[k] is not None:
            out.setdefault(elements[k], []).append(values[k])
    out = {el: tuple(v) for el, v in out.items()}
    by_label: Dict[str, set] = {}
    for lab, v in zip(labels, values):
        if lab:
            by_label.setdefault(lab, set()).add(v)
    for lab, vs in by_label.items():
        if len(vs) == 1 and type(next(iter(vs))) is int and lab not in out:
            out[lab] = next(iter(vs))
    return out


def _atom_rows(block: Any, n_rows: int) -> List[int]:
    """The ``_atom_site`` row of every atom ``read_cif`` expands, in atom order (ASE's ``spacegroup_kinds``); the
    rows in their own order when the expansion cannot be had."""
    try:
        atoms = block.get_atoms()
        kinds = atoms.arrays.get("spacegroup_kinds")
        if kinds is not None:
            index = [int(k) for k in kinds]
            if all(0 <= k < n_rows for k in index):
                return index
        if len(atoms) == n_rows:
            return list(range(n_rows))
    except Exception:  # boundary: an expansion ASE refuses leaves the rows as written
        pass
    return list(range(n_rows))
