"""The combine kinds' functions (round 61): Strain/Deform Cell (``cell.strain``) and Merge/Stack Structures
(``merge.insert``, ``merge.stack``).

Strain (``strain``). The cell's rows are its periodic lattice vectors in MACE's frame (a 2D cell in xy, a 1D one
along x, CORE I2), so the periodic Cartesian axes are x, y and z of a crystal, x and y of a sheet and x of a chain. A
uniaxial strain p scales one lattice vector by 1 + p (the others stay) or, along a Cartesian axis, is the tensor ε
with that one diagonal entry; biaxial is the same for two vectors or two axes; hydrostatic scales every periodic
vector by 1 + p; a matrix is the tensor ε as typed (line i, number j = ε_ij). The new cell is cell · (I + ε) with the
cell's rows the lattice vectors, so a row vector v becomes v + v·ε; a matrix that is not symmetric is a deformation
with a rotation. A strain with a component along a non-periodic direction is refused (R-comb-2), so a sheet or a
chain keeps its periodicity, and the box of a non-periodic direction (only a drawing box, CORE I3) never changes.
The atoms keep their fractional coordinates along the periodic axes and their heights along the others ("Follow
the cell", the ruling's rule), or their Cartesian positions. The result's ``info`` holds the full 3 × 3 deformation
F − I in percent (``strain_tensor``) and the new periodic rows in terms of the old ones (``cell_map``: new row i =
Σ_j T_ij × old row j), which does not depend on the frame, so the GUI applies the same strain to the open document
in place (``EditSession.op_set_cell`` with that matrix).

Stack (``merge.stack``). The two layers' in-plane cells are matched as given: the top cell's basis is chosen among
the unimodular ones (entries within ±2) so that the map G from the bottom cell to it is nearest to the identity, and
the mismatch is the largest |σ − 1| of G's singular values (for an isotropic pair |a_top − a_bottom| / a_bottom, the
moiré kind's measure); no supercell is searched (Interface, lattice matched, does that). A mismatch above
``stack.max_strain`` is refused (R-comb-6); one inside it strains the chosen layer to the common cell (the atoms
keep their fractional coordinates) and is a warning line in the readout. The top layer is shifted by the in-plane
offset, wrapped into the cell and put ``stack.distance`` above the bottom layer's top atoms; the result is 2D in
MACE's frame with the bottom layer's atoms first.

Insert (``merge.insert``). The pores are the accessible features of ``mace.analysis.porosity.analyze`` for the
probe (the shared code path of the GUI's porosity tab and ``pack.pore``), each at the center of its largest
included sphere (``Di_center_cart``), largest first. The molecule's centroid goes to the chosen pore center, a
fractional position, or ``insert.distance`` from a selected atom toward the nearest pore center, in the file's
orientation, the one of a fixed set of 60 (a Fibonacci sphere of axes, each with its own spin) with the most room, or
one drawn with the seed. Every molecule-structure pair, and the molecule against its own periodic images, is
checked under the minimum-image rule against ``insert.overlap`` × the sum of the bond radii
(``mace.gui.structures._bond_radii``, the bond rule's radii): an overlap is refused (R-comb-5), never moved.

An area module (BK4): numpy, ``mace.core`` and ``mace.builder`` at module level; ``mace.analysis``, the structure
reader and the GUI's bond radii only inside the functions.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from mace.builder.base import GUI_BOX_VACUUM_A, NOCTX, Built, Estimate, KindError
from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

BUILDER_AREA = True          # BK4: an area module (numpy at module level, the rest inside functions)

# --- refusals (BK104; CODES R-1: one sentence, no trailing period) ---------------------------------------
R_COMB_1 = "Matrix line {n}: write three numbers"
R_COMB_2 = "This structure is not periodic along {axis}"
R_COMB_3 = "A strain of {p} % makes the cell degenerate"
R_COMB_4 = "The molecule must be a 0D structure; {name} is {dim}"
R_COMB_5 = "The molecule overlaps the structure here: {a}-{b} at {d} Å; choose another site or a larger pore"
R_COMB_6 = ("The two layers' cells differ by {s} % (limit {max} %); make matching supercells first, or use Interface "
            "(lattice matched)")
#: provisional (no row in the brief's table): a strain of 0 % in a percent mode
R_COMB_ZERO = "A strain of 0 % leaves the cell as it is; give a positive or a negative percent"
#: provisional: a matrix of more or fewer than three lines
R_COMB_LINES = "Write the strain matrix as three lines of three numbers, the lines separated by ;"
#: provisional: a pore number beyond the pores the probe reaches
R_COMB_PORE = "There is no pore {k}: probe {probe} reaches {n} accessible pores here; choose 1 to {n}"

#: the summary's notes
FIT_NOTE = "the molecule fits the pore's included sphere ({di} Å)"
LARGER_NOTE = "larger than the pore's included sphere ({di} Å)"
MANY_NOTE = "one molecule per run; for many guests use Guests in Pores…"
#: one pore of the list (the readout's note and ``info["pores"]``)
PORE_LABEL = "pore {k}: {di} Å across at ({x}, {y}, {z})"

#: the fixed orientation set of insert.orient = "best": axes on a Fibonacci sphere, each with its own spin
N_ORIENT = 60
#: the golden angle (rad) between the spins of consecutive orientations
_GOLDEN = math.pi * (3.0 - math.sqrt(5.0))
_MISMATCH_ZERO = 1e-9       # a mismatch below this is a homobilayer's (no warning line)
_MIN_RATIO = 1e-6           # a cell whose volume (area, length) shrinks below this fraction is degenerate
_SHIFT_RANGE = 2            # entries of the unimodular basis changes tried for the top layer's cell


def _refuse(reason: str, *, axis: str = "", category: str = "setting", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(reason, axis=axis, category=category, value=value)])


def _values(kind_id: str, values: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The kind's spec defaults, overlaid with the given values that are not None (a direct call or an estimate may
    give only some values; ``Registry.run`` gives the resolved ones)."""
    from mace.builder.kinds.combine import KINDS
    kind = next(k for k in KINDS if k.id == kind_id)
    out = {s.key: s.default for s in kind.params}
    out.update({k: v for k, v in dict(values or {}).items() if v is not None})
    return out


def _num(x: float, digits: int = 6) -> str:
    from mace.codes.labels import fmt_num
    return fmt_num(round(float(x), digits) + 0.0)


def _pct(fraction: float) -> str:
    return f"{100.0 * fraction:.2f}"


def _signed(p: float) -> str:
    return ("+" if p > 0 else "") + _num(p)


def _formula(numbers: Sequence[int]) -> str:
    from mace.utils.formula import ELEMENTS, count_symbols, format_formula
    return format_formula(count_symbols(ELEMENTS[int(z) - 1] for z in numbers), "hill")


def _symbols(numbers: Sequence[int]) -> List[str]:
    from mace.utils.formula import ELEMENTS
    return [ELEMENTS[int(z) - 1] for z in numbers]


def _dim(structure: Structure) -> str:
    from mace.builder import deps
    return deps.period_label(structure.periodicity)


@functools.lru_cache(maxsize=8)
def _read_cached(path: str, mtime_ns: int, size: int, key: str) -> Structure:
    from mace.builder import cli
    try:
        return cli.read_structure(Path(path))
    except cli.Refused as exc:
        raise RefusedError([Refusal(r, axis=key, category="input") for r in exc.reasons]) from None


def _read_file(value: Any, key: str) -> Tuple[Structure, str]:
    """A ``file`` value (a path or ``{path, sha256?}``) through MACE's one structure reader (cached by path, time and
    size: the form and the preview ask again at every change), refused under ``key``'s field."""
    path = value.get("path") if isinstance(value, Mapping) else value
    p = Path(str(path))
    try:
        st = p.stat()
    except OSError:
        from mace.builder import cli
        raise _refuse(cli.NOT_A_FILE.format(path=p), axis=key, category="input") from None
    return _read_cached(str(p), int(st.st_mtime_ns), int(st.st_size), key), p.name


def _box_rows(structure: Structure, cell_rows: Sequence[Sequence[float]]) -> Tuple[Tuple[float, float, float], ...]:
    """The 3 × 3 cell ``Structure.to_ase(vacuum=GUI_BOX_VACUUM_A)`` gives (the estimate's outline): the periodic rows,
    and along each non-periodic axis the atoms' extent plus the box's vacuum."""
    pos = np.asarray(structure.positions, float).reshape(-1, 3)
    rows: List[Tuple[float, float, float]] = []
    for i in range(3):
        if i < len(cell_rows):
            rows.append(tuple(float(x) for x in cell_rows[i]))
        else:
            e = [0.0, 0.0, 0.0]
            e[i] = float(np.ptp(pos[:, i])) + GUI_BOX_VACUUM_A if len(pos) else GUI_BOX_VACUUM_A
            rows.append(tuple(e))
    return tuple(rows)


def _fields(source: Structure) -> Dict[str, Any]:
    """The per-site and whole-structure fields a geometric change keeps (the symmetry hint, the velocities and the
    record are not kept: the new cell is another structure)."""
    out: Dict[str, Any] = {}
    for name in ("labels", "magmoms", "groups", "bonds"):
        v = getattr(source, name)
        if v:
            out[name] = v
    out["charge"] = source.charge
    out["n_unpaired"] = source.n_unpaired
    return out


# --- cell.strain ----------------------------------------------------------------------------------------------

_LATTICE = {"a": 0, "b": 1, "c": 2}
_CART = {"x": 0, "y": 1, "z": 2}
_CART_NAMES = "xyz"
_LATTICE_NAMES = "abc"


class StrainPlan(NamedTuple):
    old: np.ndarray              # 3 × 3: the periodic rows, then unit vectors along the non-periodic axes
    new: np.ndarray              # 3 × 3: the same with the strained periodic rows
    n_periodic: int
    text: str                    # "uniaxial +1 % along a"
    tensor: np.ndarray           # 3 × 3: F − I in percent (new = old · F)
    cell_map: np.ndarray         # P × P: new periodic row i = Σ_j T_ij old periodic row j
    symmetric: bool
    follow: bool


def _full(structure: Structure) -> Tuple[np.ndarray, int]:
    """The periodic lattice rows, completed by the unit vectors of the non-periodic axes (MACE's frame puts a sheet
    in xy and a chain along x, so they are orthogonal to the periodic ones)."""
    rows = [list(map(float, v)) for v in structure.lattice if v is not None]
    n = len(rows)
    for i in range(n, 3):
        e = [0.0, 0.0, 0.0]
        e[i] = 1.0
        rows.append(e)
    return np.array(rows, float), n


def parse_matrix(text: Any) -> np.ndarray:
    """``strain.matrix``: three lines (separated by a newline or ;) of three numbers (separated by spaces or
    commas), in percent; R-comb-1 names the first line that is not three numbers."""
    lines = [ln.strip() for ln in str(text or "").replace(";", "\n").splitlines() if ln.strip()]
    rows = []
    for n, ln in enumerate(lines, start=1):
        parts = [p for p in ln.replace(",", " ").split() if p]
        try:
            row = [float(p) for p in parts]
        except ValueError:
            row = []
        if len(row) != 3 or not all(math.isfinite(x) for x in row):
            raise _refuse(R_COMB_1.format(n=n), axis="strain.matrix", value=ln)
        rows.append(row)
    if len(rows) != 3:
        raise _refuse(R_COMB_LINES, axis="strain.matrix", value=len(rows))
    return np.array(rows, float)


def _not_periodic(axis: str, key: str) -> RefusedError:
    return _refuse(R_COMB_2.format(axis=axis), axis=key, value=axis)


def strain_plan(source: Structure, values: Optional[Mapping[str, Any]]) -> StrainPlan:
    """The strained cell of ``source`` for the values (the module docstring has the algebra); every refusal of
    ``cell.strain`` is raised here, before anything is built."""
    v = _values("cell.strain", values)
    old, n = _full(source)
    mode = str(v["strain.mode"])
    lattice = old[:n].copy()
    eps = np.zeros((3, 3))
    if mode == "matrix":
        if v.get("strain.matrix") in (None, ""):
            raise _refuse("Strain matrix needs a value", axis="strain.matrix")
        m = parse_matrix(v["strain.matrix"])
        for i in range(n, 3):
            if np.any(m[i] != 0.0) or np.any(m[:, i] != 0.0):
                raise _not_periodic(_CART_NAMES[i], "strain.matrix")
        eps = m / 100.0
        new_rows = lattice @ (np.eye(3) + eps)
        text = "matrix " + " / ".join(" ".join(_num(x) for x in row) for row in m) + " %"
        size = float(np.abs(m).max())
    else:
        p = float(v["strain.percent"])
        if p == 0.0:
            raise _refuse(R_COMB_ZERO, axis="strain.percent", value=p)
        f = p / 100.0
        size = p
        new_rows = lattice.copy()
        if mode == "hydrostatic":
            new_rows = lattice * (1.0 + f)
            text = f"hydrostatic {_signed(p)} % along " + ", ".join(_LATTICE_NAMES[:n])
        elif mode == "uniaxial":
            axis = str(v["strain.axis"])
            if axis in _LATTICE:
                i = _LATTICE[axis]
                if i >= n:
                    raise _not_periodic(axis, "strain.axis")
                new_rows[i] = lattice[i] * (1.0 + f)
            else:
                i = _CART[axis]
                if i >= n:
                    raise _not_periodic(axis, "strain.axis")
                eps[i, i] = f
                new_rows = lattice @ (np.eye(3) + eps)
            text = f"uniaxial {_signed(p)} % along {axis}"
        elif mode == "biaxial":
            plane = str(v["strain.plane"])
            names = _LATTICE if plane[0] in _LATTICE else _CART
            idx = [names[c] for c in plane]
            bad = next((c for c, i in zip(plane, idx) if i >= n), None)
            if bad is not None:
                raise _not_periodic(bad, "strain.plane")
            if names is _LATTICE:
                for i in idx:
                    new_rows[i] = lattice[i] * (1.0 + f)
            else:
                for i in idx:
                    eps[i, i] = f
                new_rows = lattice @ (np.eye(3) + eps)
            text = f"biaxial {_signed(p)} % along {plane}"
        else:
            raise KindError(f"cell.strain: unknown strain.mode {mode!r}")
    new = old.copy()
    new[:n] = new_rows
    ratio = abs(float(np.linalg.det(new))) / abs(float(np.linalg.det(old)))
    if ratio < _MIN_RATIO or np.any(np.linalg.norm(new[:n], axis=1) < _MIN_RATIO):
        raise _refuse(R_COMB_3.format(p=_num(size)), axis="strain.matrix" if mode == "matrix" else "strain.percent")
    deform = np.linalg.solve(old, new)                  # old · F = new
    tensor = (deform - np.eye(3)) * 100.0
    cell_map = (new @ np.linalg.inv(old))[:n, :n]
    symmetric = bool(np.allclose(tensor, tensor.T, rtol=0.0, atol=1e-9))
    return StrainPlan(old, new, n, text, tensor, cell_map, symmetric, str(v["strain.atoms"]) == "follow")


def _strained(source: Structure, plan: StrainPlan) -> Structure:
    pos = np.asarray(source.positions, float).reshape(-1, 3)
    if plan.follow and len(pos):
        pos = (pos @ np.linalg.inv(plan.old)) @ plan.new
    rows: List[Optional[List[float]]] = [list(map(float, r)) for r in plan.new[:plan.n_periodic]]
    rows += [None] * (3 - plan.n_periodic)
    s = Structure.from_cell(list(source.numbers), pos.tolist(), rows, pbc=source.pbc, **_fields(source))
    if s.periodicity != source.periodicity:
        raise KindError(f"cell.strain: the strained cell is {s.periodicity}D, the source {source.periodicity}D")
    return s


def _size_change(plan: StrainPlan) -> str:
    what = {3: "volume", 2: "area", 1: "length"}[plan.n_periodic]
    ratio = abs(float(np.linalg.det(plan.new))) / abs(float(np.linalg.det(plan.old)))
    return f"{what} {_signed(round((ratio - 1.0) * 100.0, 2))} %"


def _tensor_text(t: np.ndarray) -> str:
    return "strain tensor (%) [" + " / ".join(" ".join(_num(x, 4) for x in row) for row in t) + "]"


def strain_estimate(source, values) -> Estimate:
    """cell.strain's estimate: the source's count and the strained cell (with the box ``to_ase`` makes along the
    non-periodic axes), numpy only; ``Estimate(None)`` before a source is given."""
    if source is None or not getattr(source, "periodicity", 0):
        return Estimate(None)
    plan = strain_plan(source, values)
    return Estimate(n_atoms=source.n_sites, cell=_box_rows(source, plan.new[:plan.n_periodic]),
                    summary=f"strained: {plan.text}")


def strain(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """cell.strain: the source with its cell strained (uniaxial, biaxial, hydrostatic or a matrix); the atoms follow
    the cell or keep their Cartesian positions. A 2D or 1D result is put back in MACE's frame and keeps its
    periodicity."""
    if source is None or source.periodicity == 0:
        raise KindError("BK19: cell.strain needs a periodic source")
    plan = strain_plan(source, values)
    ctx.check()
    s = _strained(source, plan)
    clauses = [f"{_formula(s.numbers)}, {s.n_sites:,} atoms", f"strained {plan.text}", _size_change(plan),
               _tensor_text(plan.tensor)]
    if not plan.symmetric:
        clauses.append("the matrix is not symmetric: a deformation with a rotation")
    if not plan.follow:
        clauses.append("atoms kept at their Cartesian positions")
    info = {"strain_tensor": [[float(x) for x in row] for row in plan.tensor],
            "cell_map": [[float(x) for x in row] for row in plan.cell_map],
            "strain_text": plan.text, "symmetric": plan.symmetric, "atoms_follow": plan.follow}
    return Built(structure=s, summary="; ".join(clauses), modifications=(f"strained: {plan.text}",), info=info)


# --- merge.stack ----------------------------------------------------------------------------------------------

class StackPlan(NamedTuple):
    bottom: Structure
    top: Structure
    top_name: str
    top_xyz: np.ndarray          # k × 3: the top layer's positions (turned over when asked), its own frame
    top_frac: np.ndarray         # k × 2: in the matched basis of the top cell
    cell: np.ndarray             # 2 × 2: the common in-plane cell (rows)
    mismatch: float              # the largest |σ - 1| of the map from the bottom cell to the matched top cell
    strain_top: float            # signed: the top layer's strain to the common cell (0 when it keeps its cell)
    strain_bottom: float
    flipped: bool


def _plane(structure: Structure) -> np.ndarray:
    return np.array([[float(v[0]), float(v[1])] for v in structure.lattice[:2]], float)


def _signed_stretch(m: np.ndarray) -> float:
    """The principal stretch of the 2 × 2 map ``m`` farthest from 1, as σ - 1 (signed)."""
    s = np.linalg.svd(m, compute_uv=False) - 1.0
    return float(s[int(np.argmax(np.abs(s)))])


@functools.lru_cache(maxsize=1)
def _unimodular() -> Tuple[np.ndarray, ...]:
    """The integer 2 × 2 matrices with entries within ±_SHIFT_RANGE and determinant ±1, the identity first."""
    r = range(-_SHIFT_RANGE, _SHIFT_RANGE + 1)
    out = [np.eye(2, dtype=int)]
    for a in r:
        for b in r:
            for c in r:
                for d in r:
                    if abs(a * d - b * c) == 1 and not (a == 1 and b == 0 and c == 0 and d == 1):
                        out.append(np.array([[a, b], [c, d]], dtype=int))
    return tuple(out)


def _match(bottom: np.ndarray, top: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(M, G): the basis change M of the top cell (M · top keeps the bottom cell's handedness) whose map G from the
    bottom cell (bottom · G = M · top) is nearest to the identity; ties keep the first in ``_unimodular``'s order."""
    sign = np.sign(np.linalg.det(bottom))
    inv = np.linalg.inv(bottom)
    best, best_m, best_g = None, None, None
    for m in _unimodular():
        t = m @ top
        if np.sign(np.linalg.det(t)) != sign:
            continue
        g = inv @ t
        cost = float(np.linalg.norm(g - np.eye(2)))
        if best is None or cost < best - 1e-12:
            best, best_m, best_g = cost, m, g
    return best_m, best_g


def stack_plan(source: Structure, values: Optional[Mapping[str, Any]]) -> StackPlan:
    v = _values("merge.stack", values)
    if v.get("stack.top") is None:
        top, name = source, "a copy of this structure"
    else:
        top, name = _read_file(v["stack.top"], "stack.top")
        if top.periodicity != 2:
            from mace.builder import moire
            raise _refuse(moire.R_MOIRE_TOP.format(name=name, dim=_dim(top)), axis="stack.top", category="input")
    bottom_cell = _plane(source)
    top_cell = _plane(top)
    xyz = np.asarray(top.positions, float).reshape(-1, 3).copy()
    flipped = bool(v.get("stack.flip"))
    if flipped:                                  # a half turn about x: y -> -y, z -> -z
        xyz[:, 1:] *= -1.0
        top_cell[:, 1] *= -1.0
    frac = xyz[:, :2] @ np.linalg.inv(top_cell)
    m, g = _match(bottom_cell, top_cell)
    matched = m @ top_cell
    frac = frac @ np.linalg.inv(m)
    mismatch = float(np.abs(np.linalg.svd(g, compute_uv=False) - 1.0).max())
    limit = float(v["stack.max_strain"])
    if mismatch > limit + 1e-12:
        raise _refuse(R_COMB_6.format(s=_pct(mismatch), max=f"{100.0 * limit:g}"), axis="stack.max_strain",
                      value=round(mismatch, 6))
    which = str(v["stack.strained"])
    cell = {"top": bottom_cell, "bottom": matched, "both": 0.5 * (bottom_cell + matched)}[which]
    st = _signed_stretch(np.linalg.inv(matched) @ cell) if which != "bottom" else 0.0
    sb = _signed_stretch(np.linalg.inv(bottom_cell) @ cell) if which != "top" else 0.0
    return StackPlan(source, top, name, xyz, frac, cell, mismatch, st, sb, flipped)


def _strain_line(layer: str, s: float) -> str:
    if s > 0:
        return f"{layer} layer stretched by {_pct(s)} %"
    return f"{layer} layer compressed by {_pct(-s)} %"


def stack_estimate(source, values) -> Estimate:
    """merge.stack's estimate: both layers' counts and the common cell (with the box ``to_ase`` makes along z),
    numpy only; ``Estimate(None)`` before a 2D source is given."""
    if source is None or getattr(source, "periodicity", None) != 2:
        return Estimate(None)
    plan = stack_plan(source, values)
    v = _values("merge.stack", values)
    zb = np.asarray(source.positions, float).reshape(-1, 3)[:, 2]
    zt = plan.top_xyz[:, 2]
    thick = float(np.ptp(zb)) + float(v["stack.distance"]) + float(np.ptp(zt))
    a, b = (np.append(r, 0.0) for r in plan.cell)
    cell = ((float(np.linalg.norm(a)), 0.0, 0.0),
            (float(a @ b / np.linalg.norm(a)), float(abs(a[0] * b[1] - a[1] * b[0]) / np.linalg.norm(a)), 0.0),
            (0.0, 0.0, thick + GUI_BOX_VACUUM_A))
    return Estimate(n_atoms=source.n_sites + plan.top.n_sites, cell=cell,
                    summary=f"two layers, {source.n_sites + plan.top.n_sites:,} atoms")


def _merged(first: Structure, second: Structure, numbers: Sequence[int], positions: np.ndarray,
            rows: Sequence[Optional[Sequence[float]]], pbc: Tuple[bool, bool, bool]) -> Structure:
    """The two structures' atoms in one (``first``'s first), with their labels (an element's symbol where one side
    has none), moments (0 where one side has none), bonds (``second``'s shifted) and charges."""
    n1 = first.n_sites
    fields: Dict[str, Any] = {}
    if first.labels or second.labels:
        fields["labels"] = tuple(list(first.labels or _symbols(first.numbers))
                                 + list(second.labels or _symbols(second.numbers)))
    if first.magmoms or second.magmoms:
        fields["magmoms"] = tuple(list(first.magmoms or [0.0] * n1)
                                  + list(second.magmoms or [0.0] * second.n_sites))
    fields["bonds"] = tuple(first.bonds) + tuple((i + n1, j + n1, float(o)) for i, j, o in second.bonds)
    fields["charge"] = first.charge + second.charge
    if first.n_unpaired is not None and second.n_unpaired is not None:
        fields["n_unpaired"] = first.n_unpaired + second.n_unpaired
    return Structure.from_cell([int(z) for z in numbers], positions.tolist(), list(rows), pbc=pbc, **fields)


def stack(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """merge.stack: the source with a second 2D layer (``stack.top``, or a copy of the source) stacked on it at the
    distance and in-plane offset given; 2D in MACE's frame, the bottom layer's atoms first."""
    if source is None or source.periodicity != 2:
        raise KindError("BK19: merge.stack needs a 2D source")
    v = _values("merge.stack", values)
    plan = stack_plan(source, values)
    ctx.check()
    pb = np.asarray(source.positions, float).reshape(-1, 3)
    if str(v["stack.strained"]) == "top":
        bottom = pb.copy()                              # the open structure's atoms as they are
    else:
        fb = pb[:, :2] @ np.linalg.inv(_plane(source))
        bottom = np.column_stack([fb @ plan.cell, pb[:, 2]])
    shift = np.array([float(v["stack.shift_a"]), float(v["stack.shift_b"])])
    ft = plan.top_frac + shift
    ft = ft - np.floor(ft + 1e-9)
    zt = plan.top_xyz[:, 2] - plan.top_xyz[:, 2].min() + float(pb[:, 2].max()) + float(v["stack.distance"])
    top = np.column_stack([ft @ plan.cell, zt])
    rows = [[float(plan.cell[0, 0]), float(plan.cell[0, 1]), 0.0], [float(plan.cell[1, 0]), float(plan.cell[1, 1]), 0.0],
            None]
    numbers = list(source.numbers) + list(plan.top.numbers)
    s = _merged(source, plan.top, numbers, np.concatenate([bottom, top]), rows, (True, True, False))
    clauses = [f"{_formula(s.numbers)}, {s.n_sites:,} atoms", f"two layers {_num(float(v['stack.distance']))} Å apart"]
    if shift.any():
        clauses.append(f"top layer offset by ({_num(shift[0], 4)}, {_num(shift[1], 4)}) of the cell")
    if plan.mismatch > _MISMATCH_ZERO:
        if plan.strain_top:
            clauses.append(_strain_line("top", plan.strain_top))
        if plan.strain_bottom:
            clauses.append(_strain_line("bottom", plan.strain_bottom))
    if plan.flipped:
        clauses.append("the top layer turned over")
    mods = (f"stacked {_formula(plan.top.numbers)} ({plan.top_name}) at {_num(float(v['stack.distance']))} Å",)
    info = {"mismatch": plan.mismatch, "strain_top": plan.strain_top, "strain_bottom": plan.strain_bottom,
            "n_bottom": source.n_sites}
    return Built(structure=s, summary="; ".join(clauses), modifications=mods, info=info)


# --- merge.insert ---------------------------------------------------------------------------------------------

class Pore(NamedTuple):
    k: int                       # 1 = the largest
    di: float                    # Å: the included sphere's diameter
    center: np.ndarray           # Cartesian, the source's frame
    frac: np.ndarray
    label: str


#: the last few structures' pores (the analysis takes seconds; a dialog previews the same framework many times)
_PORES: Dict[Tuple[Any, ...], List["Pore"]] = {}
_PORES_KEEP = 4


def pores(source: Structure, probe: str, ctx: Any = NOCTX) -> List[Pore]:
    """The accessible pores of a 3D framework for ``probe``: ``porosity.analyze``'s accessible features at the
    center of their largest included sphere, largest first (ties in the analysis's order); R_PACK_2 when the probe
    reaches no volume. Kept for the last ``_PORES_KEEP`` (structure, probe) pairs."""
    key = (tuple(source.numbers), tuple(source.positions), tuple(source.lattice), str(probe))
    if key in _PORES:
        return list(_PORES[key])
    found = _analyze_pores(source, probe, ctx)
    while len(_PORES) >= _PORES_KEEP:
        _PORES.pop(next(iter(_PORES)))
    _PORES[key] = found
    return list(found)


def _analyze_pores(source: Structure, probe: str, ctx: Any) -> List[Pore]:
    from mace.analysis import porosity
    from mace.builder import packing
    ast = packing._to_analysis(source)
    res = porosity.analyze(ast, probe=probe, surface_samples=20, check=ctx.check)
    feats = [f for f in res.get("features") or () if f.get("accessible") and f.get("Di_center_cart") is not None]
    if float(res["AV"]["A3"]) <= 0.0 or not feats:
        raise _refuse(packing.R_PACK_2.format(probe=probe), axis="insert.probe", value=probe, category="structure")
    feats.sort(key=lambda f: (-float(f["Di"]), int(f["id"])))
    cell = np.array([list(map(float, r)) for r in source.lattice], float)
    out = []
    for k, f in enumerate(feats, start=1):
        c = np.array(f["Di_center_cart"], float)
        fr = c @ np.linalg.inv(cell)
        label = PORE_LABEL.format(k=k, di=f"{float(f['Di']):.2f}", x=f"{fr[0]:.2f}", y=f"{fr[1]:.2f}",
                                  z=f"{fr[2]:.2f}")
        out.append(Pore(k, float(f["Di"]), c, fr, label))
    return out


def _rotation_to(u: np.ndarray, spin: float) -> np.ndarray:
    """The rotation (acting on column vectors) that turns about z by ``spin`` and then takes z onto ``u``."""
    c, s = math.cos(spin), math.sin(spin)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, u)
    sin_t, cos_t = float(np.linalg.norm(axis)), float(z @ u)
    if sin_t < 1e-12:
        tilt = np.eye(3) if cos_t > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / sin_t
        kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        tilt = np.eye(3) + sin_t * kx + (1.0 - cos_t) * (kx @ kx)
    return tilt @ rz


@functools.lru_cache(maxsize=1)
def orientations() -> Tuple[np.ndarray, ...]:
    """The fixed set of ``N_ORIENT`` rotations of insert.orient = "best": axes on a Fibonacci sphere (the porosity
    module's ``_fib_sphere``), the k-th with a spin of k golden angles."""
    from mace.analysis import porosity
    dirs = porosity._fib_sphere(N_ORIENT)
    return tuple(_rotation_to(np.asarray(u, float), k * _GOLDEN) for k, u in enumerate(dirs))


def random_rotation(seed: int) -> np.ndarray:
    """A uniformly random rotation drawn with ``seed`` (K. Shoemake's unit quaternion, Graphics Gems III, 1992)."""
    u1, u2, u3 = np.random.default_rng(int(seed)).random(3)
    q = (math.sqrt(1 - u1) * math.sin(2 * math.pi * u2), math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
         math.sqrt(u1) * math.sin(2 * math.pi * u3), math.sqrt(u1) * math.cos(2 * math.pi * u3))
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_IMAGES = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)


def contacts(cell: np.ndarray, guest: np.ndarray, host: np.ndarray) -> np.ndarray:
    """g × h: the minimum-image distance of each guest position to each host position in the 3D cell (the fractional
    difference wrapped into [-0.5, 0.5), then the 27 neighboring images)."""
    inv = np.linalg.inv(cell)
    d = (guest[:, None, :] - host[None, :, :]) @ inv
    d -= np.round(d)
    best = None
    for t in _IMAGES:
        r = np.linalg.norm((d + t) @ cell, axis=2)
        best = r if best is None else np.minimum(best, r)
    return best


def self_contacts(cell: np.ndarray, guest: np.ndarray) -> np.ndarray:
    """g × g: each guest atom's distance to the other atoms' (and its own) periodic images, the molecule itself left
    out (a molecule wider than the cell meets its own images)."""
    out = None
    for t in _IMAGES:
        if not t.any():
            continue
        shift = t @ cell
        r = np.linalg.norm(guest[:, None, :] - (guest[None, :, :] + shift), axis=2)
        out = r if out is None else np.minimum(out, r)
    return out


class _Placed(NamedTuple):
    positions: np.ndarray        # the guest's positions
    ratio: float                 # the closest contact over the sum of the bond radii
    pair: Tuple[str, str, float]


def _place(cell, host, host_syms, r_host, guest0, guest_syms, r_guest, center, rot) -> _Placed:
    pos = guest0 @ rot.T + center
    d = contacts(cell, pos, host)
    ratio = d / (r_guest[:, None] + r_host[None, :])
    i, j = np.unravel_index(int(np.argmin(ratio)), ratio.shape)
    best = (float(ratio[i, j]), f"{guest_syms[i]}{i + 1}", f"{host_syms[j]}{j + 1}", float(d[i, j]))
    ds = self_contacts(cell, pos)
    rs = ds / (r_guest[:, None] + r_guest[None, :])
    a, b = np.unravel_index(int(np.argmin(rs)), rs.shape)
    if float(rs[a, b]) < best[0]:
        best = (float(rs[a, b]), f"{guest_syms[a]}{a + 1}", f"{guest_syms[b]}{b + 1}", float(ds[a, b]))
    return _Placed(pos, best[0], (best[1], best[2], best[3]))


def _nearest(cell: np.ndarray, point: np.ndarray, centers: Sequence[np.ndarray]) -> np.ndarray:
    """The vector from ``point`` to the nearest image of the nearest of ``centers``."""
    best = None
    for c in centers:
        d = (np.asarray(c) - point) @ np.linalg.inv(cell)
        d -= np.round(d)
        for t in _IMAGES:
            v = (d + t) @ cell
            if best is None or float(np.linalg.norm(v)) < float(np.linalg.norm(best)):
                best = v
    return best


def insert(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """merge.insert: one molecule (a 0D structure file) at a pore center of a 3D framework, a fractional position or
    beside a selected atom, in the chosen orientation; refused when any of its atoms overlaps the structure. The
    result keeps the source's cell, the host's atoms first and unchanged."""
    if source is None or source.periodicity != 3:
        raise KindError("BK19: merge.insert needs a 3D source")
    v = _values("merge.insert", values)
    if v.get("insert.molecule") is None:
        raise _refuse("Molecule needs a value", axis="insert.molecule", category="input")
    guest, name = _read_file(v["insert.molecule"], "insert.molecule")
    if guest.periodicity != 0:
        raise _refuse(R_COMB_4.format(name=name, dim=_dim(guest)), axis="insert.molecule", category="input")
    if not guest.n_sites:
        raise _refuse(R_COMB_4.format(name=name, dim="empty"), axis="insert.molecule", category="input")
    from mace.gui.structures import _bond_radii
    cell = np.array([list(map(float, r)) for r in source.lattice], float)
    host = np.asarray(source.positions, float).reshape(-1, 3)
    g = np.asarray(guest.positions, float).reshape(-1, 3)
    guest0 = g - g.mean(axis=0)
    probe = str(v["insert.probe"])
    at = str(v["insert.at"])
    found: List[Pore] = []
    pore: Optional[Pore] = None
    ctx.progress(0.02, "pores")
    if at in ("pore", "atom"):
        found = pores(source, probe, ctx)
    if at == "pore":
        k = int(v.get("insert.pore") or 1)
        if k > len(found):
            raise _refuse(R_COMB_PORE.format(k=k, probe=probe, n=len(found)), axis="insert.pore", value=k)
        pore = found[k - 1]
        center = pore.center
    elif at == "position":
        if v.get("insert.position") is None:
            raise _refuse("Position (fractional) needs a value", axis="insert.position")
        center = np.asarray(v["insert.position"], float) @ cell
    elif at == "atom":
        site = v.get("insert.site")
        if not site:
            raise _refuse("Atom needs a value", axis="insert.site")
        j = int(site[0])
        if not 0 <= j < source.n_sites:
            raise _refuse(f"There is no atom {j + 1} in this structure", axis="insert.site", value=j + 1)
        to = _nearest(cell, host[j], [p.center for p in found])
        n = float(np.linalg.norm(to))
        u = to / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
        center = host[j] + float(v["insert.distance"]) * u
    else:
        raise KindError(f"merge.insert: unknown insert.at {at!r}")
    ctx.check()
    host_syms, guest_syms = _symbols(source.numbers), _symbols(guest.numbers)
    r_host = np.asarray(_bond_radii(np.asarray(source.numbers)), float)
    r_guest = np.asarray(_bond_radii(np.asarray(guest.numbers)), float)
    orient = str(v["insert.orient"])
    if orient == "as_is":
        placed = _place(cell, host, host_syms, r_host, guest0, guest_syms, r_guest, center, np.eye(3))
    elif orient == "random":
        if seed is None:
            raise KindError("merge.insert: a random orientation needs the seed")
        placed = _place(cell, host, host_syms, r_host, guest0, guest_syms, r_guest, center, random_rotation(seed))
    else:
        placed = None
        for k, rot in enumerate(orientations()):
            if k % 10 == 0:
                ctx.check()
            p = _place(cell, host, host_syms, r_host, guest0, guest_syms, r_guest, center, rot)
            if placed is None or p.ratio > placed.ratio + 1e-12:
                placed = p
    limit = float(v["insert.overlap"])
    if placed.ratio < limit:
        a, b, d = placed.pair
        raise _refuse(R_COMB_5.format(a=a, b=b, d=f"{d:.2f}"), axis={"pore": "insert.pore", "position":
                      "insert.position", "atom": "insert.site"}[at], category="structure")
    fr = center @ np.linalg.inv(cell)
    where = f"({fr[0]:.3f}, {fr[1]:.3f}, {fr[2]:.3f})"
    numbers = list(source.numbers) + list(guest.numbers)
    s = _merged(source, guest, numbers, np.concatenate([host, placed.positions]), [list(r) for r in cell],
                (True, True, True))
    gform = _formula(guest.numbers)
    clauses = [f"{_formula(s.numbers)}, {s.n_sites:,} atoms",
               f"{gform} inserted at {where}" + (f" (pore {pore.k})" if pore is not None else "")]
    if pore is not None:
        from mace.analysis._radii_data import CCDC
        reach = float(max(np.linalg.norm(guest0[i]) + float(CCDC.get(sym, 2.0)) for i, sym in enumerate(guest_syms)))
        di = f"{pore.di:.2f}"
        clauses.append(FIT_NOTE.format(di=di) if 2.0 * reach <= pore.di else LARGER_NOTE.format(di=di))
    a, b, d = placed.pair
    clauses.append(f"tightest contact {a}-{b} at {d:.2f} Å")
    if found:
        clauses.append(f"{len(found)} accessible {'pore' if len(found) == 1 else 'pores'} for probe {probe}, "
                       "largest first")
        clauses += [p.label for p in found]
    clauses.append(MANY_NOTE)
    info = {"pores": [{"k": p.k, "di": p.di, "frac": [float(x) for x in p.frac], "label": p.label} for p in found],
            "center_frac": [float(x) for x in fr], "n_host": source.n_sites}
    return Built(structure=s, summary="; ".join(clauses), modifications=(f"inserted {gform} at {where}",), info=info)
