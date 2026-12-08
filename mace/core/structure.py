"""The code-neutral structure record and its build record (CORE contract §1, §2).

``Structure`` is the one geometry every code reads and writes: true atomic numbers, Cartesian
positions in Å and the lattice vectors of the periodic axes only, in one canonical frame (I2).
Periodicity is always explicit (I1): it comes from ``lattice`` and is never detected here; vacuum
is not part of the record (I3). ``BuildRecord`` says how a structure was built (Builder recipes).

Stdlib only at import time. ASE is imported only inside ``Structure.to_ase``/``Structure.from_ase``.
"""
import dataclasses
import json
import math
import operator
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from mace.core.dimensionality import DIM_LABELS
from mace.core.identity import canonical_json

__all__ = ["Vec3", "PBC", "StructureError", "SymmetryHint", "Structure", "BuildRecord",
           "REPLAY_CLASSES", "PROVENANCE_KEYS", "DIM_LABELS"]

Vec3 = Tuple[float, float, float]
PBC = Tuple[bool, bool, bool]

# Closed list (CORE §1.4); adding a key is a reviewed change.
PROVENANCE_KEYS = ("code", "file", "sha256", "frame", "trajectory_sha256", "frame_rule",
                   "frame_method", "frame_discarded", "frame_permutation", "frame_rotation",
                   "parent", "handoff_to", "magmom_source", "detected_pbc", "detection_vacuum_A",
                   "source_license", "supercell_copies")

REPLAY_CLASSES = ("exact", "tolerance", "stored")
RECIPE_KEYS = ("kind", "params", "inputs", "seed", "components")

FRAME_TOL = 1e-6          # Å: I2 tolerance on the components that must vanish
MIN_VOLUME = 1e-8         # Å³ (3D), Å² (2D), Å (1D): smaller is degenerate
_ASE_NEEDED = "ASE is needed for this step"
#: μB: a site moment at least this large is known (QE.md Q6 "moments known", abs(m) >= 0.01); a smaller one is none.
#: One value for the QE writer, the CRYSTAL hand-off (ATOMSPIN) and the hand-off checks.
MOMENT_KNOWN_MUB = 0.01


class StructureError(ValueError):
    """Invalid structure input; the message starts with the invariant id ("I2: ...")."""


# --- small checks -------------------------------------------------------------------------------

def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_finite_float(x: Any) -> bool:
    return type(x) is float and math.isfinite(x)


def _check_vec3(v: Any, what: str) -> None:
    if type(v) is not tuple or len(v) != 3:
        raise StructureError("I7: %s must be a tuple of 3 floats, got %r" % (what, v))
    for x in v:
        if not _is_finite_float(x):
            raise StructureError("I7: %s must hold finite floats, got %r" % (what, v))


def _check_strs(t: Any, what: str) -> None:
    if type(t) is not tuple or not all(type(x) is str for x in t):
        raise StructureError("I7: %s must be a tuple of strings" % what)


def _check_pairs(t: Any, what: str) -> None:
    if type(t) is not tuple or not all(type(p) is tuple and len(p) == 2
                                       and type(p[0]) is str and type(p[1]) is str for p in t):
        raise StructureError("I7: %s must be a tuple of (str, str) pairs" % what)


def _per_site(t: tuple, n: int, what: str) -> None:
    if len(t) not in (0, n):
        raise StructureError("I7: %s has %d entries for %d sites (0 or one per site)"
                             % (what, len(t), n))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _matvec(m, v):
    return (_dot(m[0], v), _dot(m[1], v), _dot(m[2], v))


def _frame_problem(lattice) -> Optional[str]:
    """Why ``lattice`` breaks I2, or None (the None pattern, the 2D/1D orientation, degeneracy)."""
    pattern = tuple(v is not None for v in lattice)
    if pattern not in ((True, True, True), (True, True, False), (True, False, False),
                       (False, False, False)):
        return "lattice must be (v, v, v), (v, v, None), (v, None, None) or (None, None, None)"
    n = sum(pattern)
    a, b, c = lattice
    if n == 3:
        det = _dot(a, _cross(b, c))
        if abs(det) <= MIN_VOLUME:
            return "3D cell volume %.3g Å³ is degenerate" % det
    elif n == 2:
        if abs(a[1]) > FRAME_TOL or abs(a[2]) > FRAME_TOL or abs(b[2]) > FRAME_TOL:
            return "2D vectors must be a along +x and b in the xy plane (a=%r, b=%r)" % (a, b)
        if not (a[0] > 0 and b[1] > 0):
            return "2D vectors need a.x > 0 and b.y > 0 (a=%r, b=%r)" % (a, b)
        if abs(a[0] * b[1] - a[1] * b[0]) <= MIN_VOLUME:
            return "2D cell area is degenerate"
    elif n == 1:
        if abs(a[1]) > FRAME_TOL or abs(a[2]) > FRAME_TOL or not a[0] > MIN_VOLUME:
            return "1D vector must lie along +x (a=%r)" % (a,)
    return None


def _rotation_for(vectors) -> Tuple[Vec3, Vec3, Vec3]:
    """Proper rotation (rows) that puts a along +x and, for 2D, b in the xy plane with b.y > 0."""
    a = vectors[0]
    na = _norm(a)
    if na <= MIN_VOLUME:
        raise StructureError("I2: lattice vector a has zero length")
    e1 = _scale(a, 1.0 / na)
    if len(vectors) == 2:
        b = vectors[1]
        perp = _sub(b, _scale(e1, _dot(b, e1)))
        npp = _norm(perp)
        if npp <= MIN_VOLUME:
            raise StructureError("I2: 2D lattice vectors a and b are collinear")
        e2 = _scale(perp, 1.0 / npp)
        return (e1, e2, _cross(e1, e2))
    # 1D: the smallest rotation taking e1 onto +x (Rodrigues); the identity when it already is +x.
    x = (1.0, 0.0, 0.0)
    axis = _cross(e1, x)
    s = _norm(axis)
    c = e1[0]
    if s <= 1e-15:
        if c > 0:
            return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        return ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))   # 180° about z
    k = _scale(axis, 1.0 / s)
    t = 1.0 - c
    return ((c + k[0] * k[0] * t, k[0] * k[1] * t - k[2] * s, k[0] * k[2] * t + k[1] * s),
            (k[1] * k[0] * t + k[2] * s, c + k[1] * k[1] * t, k[1] * k[2] * t - k[0] * s),
            (k[2] * k[0] * t - k[1] * s, k[2] * k[1] * t + k[0] * s, c + k[2] * k[2] * t))


def _vec3(v: Any, what: str) -> Vec3:
    try:
        out = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise StructureError("I7: %s must be 3 numbers, got %r" % (what, v)) from None
    if len(out) != 3:
        raise StructureError("I7: %s must be 3 numbers, got %r" % (what, v))
    return out


def _pbc_tuple(pbc: Any) -> PBC:
    try:
        flags = tuple(pbc)
    except TypeError:
        raise TypeError("pbc must be a sequence of 3 booleans, got %r" % (pbc,)) from None
    if len(flags) != 3 or not all(f in (True, False) for f in flags):
        raise TypeError("pbc must be 3 booleans, got %r" % (pbc,))
    return tuple(bool(f) for f in flags)


def _coerce_fields(fields: Dict[str, Any]) -> Dict[str, Any]:
    """Builtin types for the optional fields a named constructor receives (C3b)."""
    out = dict(fields)
    if "labels" in out:
        out["labels"] = tuple(str(x) for x in out["labels"])
    if "groups" in out:
        out["groups"] = tuple(str(x) for x in out["groups"])
    if "magmoms" in out:
        out["magmoms"] = tuple(float(x) for x in out["magmoms"])
    if "velocities" in out:
        out["velocities"] = tuple(_vec3(v, "velocity") for v in out["velocities"])
    if "bonds" in out:
        out["bonds"] = tuple((operator.index(i), operator.index(j), float(o))
                             for i, j, o in out["bonds"])
    if "charge" in out:
        out["charge"] = operator.index(out["charge"])
    if out.get("n_unpaired") is not None:
        out["n_unpaired"] = operator.index(out["n_unpaired"])
    if "provenance" in out:
        out["provenance"] = tuple((str(k), str(v)) for k, v in out["provenance"])
    return out


# --- records ------------------------------------------------------------------------------------

# CRYSTAL's tables (its manual's Appendix A.2, A.3, A.4): 80 layer groups, 99 rod groups, 47 point groups
_GROUP_RANGES = (("space_group", 230), ("layer_group", 80), ("rod_group", 99), ("point_group", 47))


@dataclasses.dataclass(frozen=True)
class SymmetryHint:
    """Advisory symmetry (I5): consumers re-derive with their own tolerance. ``layer_group`` is in CRYSTAL's
    numbering (spglib's International Tables number goes through ``mace.core.layer_groups.crystal_number``)."""
    space_group: Optional[int] = None
    layer_group: Optional[int] = None
    rod_group: Optional[int] = None
    point_group: Optional[int] = None
    source: str = ""

    def __post_init__(self):
        for name, top in _GROUP_RANGES:
            v = getattr(self, name)
            if v is not None and not (_is_int(v) and 1 <= v <= top):
                raise StructureError("I5: %s must be an int from 1 to %d, got %r" % (name, top, v))
        if type(self.source) is not str:
            raise StructureError("I5: source must be a string")

    def to_dict(self) -> Dict[str, Any]:
        return {"space_group": self.space_group, "layer_group": self.layer_group,
                "rod_group": self.rod_group, "point_group": self.point_group, "source": self.source}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SymmetryHint":
        def opt_int(x):
            return None if x is None else operator.index(x)
        return cls(space_group=opt_int(d.get("space_group")), layer_group=opt_int(d.get("layer_group")),
                   rod_group=opt_int(d.get("rod_group")), point_group=opt_int(d.get("point_group")),
                   source=str(d.get("source", "")))


@dataclasses.dataclass(frozen=True)
class BuildRecord:
    """How a structure was built (CORE §2); the replay class lives with the Builder kind (B4)."""
    material_class: Optional[str] = None
    topology: Optional[str] = None
    building_blocks: Tuple[str, ...] = ()
    site_block: Tuple[int, ...] = ()
    modifications: Tuple[str, ...] = ()
    tool: str = ""
    parent: Optional[str] = None
    recipe: str = ""
    variant: Optional[str] = None
    provenance: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self):
        for name in ("material_class", "topology", "parent", "variant"):
            v = getattr(self, name)
            if v is not None and type(v) is not str:
                raise ValueError("B3: %s must be a string or None" % name)
        for name in ("building_blocks", "modifications"):
            v = getattr(self, name)
            if type(v) is not tuple or not all(type(x) is str for x in v):
                raise ValueError("B2: %s must be a tuple of strings" % name)
        if type(self.tool) is not str:
            raise ValueError("B3: tool must be a string")
        if type(self.provenance) is not tuple or not all(
                type(p) is tuple and len(p) == 2 and type(p[0]) is str and type(p[1]) is str
                for p in self.provenance):
            raise ValueError("B3: provenance must be a tuple of (str, str) pairs")
        self._check_recipe()
        if type(self.site_block) is not tuple:
            raise ValueError("B2: site_block must be a tuple of ints")
        n = len(self.building_blocks)
        for i in self.site_block:
            if not _is_int(i) or not (i == -1 or 0 <= i < n):
                raise ValueError("B2: site_block value %r is not -1 or an index into %d building blocks"
                                 % (i, n))
        if self.variant == "":
            raise ValueError("B3: variant is an empty string (use None)")

    def _check_recipe(self):
        if type(self.recipe) is not str:
            raise ValueError("B1: recipe must be a string")
        if self.recipe == "":
            return
        try:
            obj = json.loads(self.recipe)
            canon = canonical_json(obj)
        except (ValueError, TypeError) as exc:
            raise ValueError("B1: recipe is not canonical JSON (%s)" % exc) from None
        if canon != self.recipe:
            raise ValueError("B1: recipe is not in canonical form (sorted keys, compact separators)")
        if not isinstance(obj, dict) or "kind" not in obj or not set(obj) <= set(RECIPE_KEYS):
            raise ValueError("B1: recipe must be an object with 'kind' and keys from %s"
                             % (RECIPE_KEYS,))

    def recipe_dict(self) -> Dict[str, Any]:
        return json.loads(self.recipe) if self.recipe else {}

    def to_dict(self) -> Dict[str, Any]:
        return {"material_class": self.material_class, "topology": self.topology,
                "building_blocks": list(self.building_blocks), "site_block": list(self.site_block),
                "modifications": list(self.modifications), "tool": self.tool, "parent": self.parent,
                "recipe": self.recipe, "variant": self.variant,
                "provenance": [list(p) for p in self.provenance]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BuildRecord":
        return cls(material_class=d.get("material_class"), topology=d.get("topology"),
                   building_blocks=tuple(str(x) for x in d.get("building_blocks", ())),
                   site_block=tuple(operator.index(x) for x in d.get("site_block", ())),
                   modifications=tuple(str(x) for x in d.get("modifications", ())),
                   tool=str(d.get("tool", "")), parent=d.get("parent"), recipe=str(d.get("recipe", "")),
                   variant=d.get("variant"),
                   provenance=tuple((str(k), str(v)) for k, v in d.get("provenance", ())))


@dataclasses.dataclass(frozen=True)
class Structure:
    """A code-neutral structure in the canonical frame (CORE §1; invariants I1-I7)."""
    numbers: Tuple[int, ...]
    positions: Tuple[Vec3, ...]
    lattice: Tuple[Optional[Vec3], Optional[Vec3], Optional[Vec3]]
    labels: Tuple[str, ...] = ()
    magmoms: Tuple[float, ...] = ()
    charge: int = 0
    n_unpaired: Optional[int] = None
    symmetry: SymmetryHint = SymmetryHint()
    velocities: Tuple[Vec3, ...] = ()
    groups: Tuple[str, ...] = ()
    bonds: Tuple[Tuple[int, int, float], ...] = ()
    origin: Optional[BuildRecord] = None
    provenance: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self):
        if type(self.numbers) is not tuple:
            raise StructureError("I4: numbers must be a tuple of ints")
        for z in self.numbers:
            if not (_is_int(z) and 1 <= z <= 118):
                raise StructureError("I4: atomic number %r is not an int from 1 to 118" % (z,))
        n = len(self.numbers)
        if type(self.positions) is not tuple:
            raise StructureError("I7: positions must be a tuple")
        if len(self.positions) != n:
            raise StructureError("I7: %d positions for %d atomic numbers" % (len(self.positions), n))
        for p in self.positions:
            _check_vec3(p, "a position")
        if type(self.lattice) is not tuple or len(self.lattice) != 3:
            raise StructureError("I2: lattice must be a tuple of 3 entries (a vector or None)")
        for v in self.lattice:
            if v is not None:
                _check_vec3(v, "a lattice vector")
        problem = _frame_problem(self.lattice)
        if problem:
            raise StructureError("I2: " + problem)
        _check_strs(self.labels, "labels")
        _per_site(self.labels, n, "labels")
        if type(self.magmoms) is not tuple or not all(_is_finite_float(m) for m in self.magmoms):
            raise StructureError("I7: magmoms must be a tuple of finite floats")
        _per_site(self.magmoms, n, "magmoms")
        if not _is_int(self.charge):
            raise StructureError("I7: charge must be an int, got %r" % (self.charge,))
        if self.n_unpaired is not None and not (_is_int(self.n_unpaired) and self.n_unpaired >= 0):
            raise StructureError("I7: n_unpaired must be None or an int >= 0, got %r" % (self.n_unpaired,))
        if not isinstance(self.symmetry, SymmetryHint):
            raise StructureError("I5: symmetry must be a SymmetryHint")
        if type(self.velocities) is not tuple:
            raise StructureError("I7: velocities must be a tuple")
        for v in self.velocities:
            _check_vec3(v, "a velocity")
        _per_site(self.velocities, n, "velocities")
        _check_strs(self.groups, "groups")
        _per_site(self.groups, n, "groups")
        if type(self.bonds) is not tuple:
            raise StructureError("I7: bonds must be a tuple")
        for bond in self.bonds:
            if not (type(bond) is tuple and len(bond) == 3 and _is_int(bond[0]) and _is_int(bond[1])
                    and 0 <= bond[0] < bond[1] < n and _is_finite_float(bond[2])):
                raise StructureError("I7: bond %r must be (i, j, order) with 0 <= i < j < %d and a "
                                     "finite float order" % (bond, n))
        if self.origin is not None:
            if not isinstance(self.origin, BuildRecord):
                raise StructureError("I7: origin must be a BuildRecord or None")
            _per_site(self.origin.site_block, n, "origin.site_block")
        _check_pairs(self.provenance, "provenance")
        for key, _ in self.provenance:
            if key not in PROVENANCE_KEYS:
                raise StructureError("I7: unknown provenance key %r (allowed: %s)"
                                     % (key, ", ".join(PROVENANCE_KEYS)))

    # -- derived ---------------------------------------------------------------------------------

    @property
    def pbc(self) -> PBC:
        return tuple(v is not None for v in self.lattice)

    @property
    def periodicity(self) -> int:
        return sum(self.pbc)

    @property
    def n_sites(self) -> int:
        return len(self.numbers)

    def with_provenance(self, *pairs: Tuple[str, str]) -> "Structure":
        """A copy with ``pairs`` appended to ``provenance`` (never rewritten)."""
        return dataclasses.replace(self, provenance=self.provenance + tuple(tuple(p) for p in pairs))

    # -- canonicalizing constructor --------------------------------------------------------------

    @classmethod
    def from_cell(cls, numbers, positions, cell: Optional[Sequence[Optional[Sequence[float]]]], *,
                  pbc: PBC, **fields) -> "Structure":
        """Build a canonical ``Structure`` (CORE §1.3) from numbers, Cartesian Å positions and a cell.

        ``cell`` holds three rows (a 3-sequence or None); rows on non-periodic axes are ignored
        (I3), so ``cell`` may be None for 0D. The periodic rows, in input order, become a, b, c
        (a ``frame_permutation`` entry when the order changes); a 2D or 1D cell that breaks I2 is
        rotated rigidly (positions and velocities too) and a ``frame_rotation`` entry records the
        matrix. 3D cells are never rotated; positions are never wrapped or translated.
        """
        flags = _pbc_tuple(pbc)
        try:
            nums = tuple(operator.index(z) for z in numbers)
        except TypeError:
            raise StructureError("I4: atomic numbers must be integers, got %r" % (numbers,)) from None
        pos = tuple(_vec3(p, "a position") for p in positions)
        periodic = [i for i in range(3) if flags[i]]
        rows = [None, None, None] if cell is None else list(cell)
        if len(rows) != 3:
            raise StructureError("I2: cell must have 3 rows (a vector or None), got %d" % len(rows))
        vectors = []
        for i in periodic:
            if rows[i] is None:
                raise StructureError("I2: periodic axis %d has no lattice vector" % i)
            vectors.append(_vec3(rows[i], "a lattice vector"))
        fields = _coerce_fields(fields)
        prov = list(fields.pop("provenance", ()))
        order = periodic + [i for i in range(3) if not flags[i]]
        if order != [0, 1, 2]:
            prov.append(("frame_permutation", ",".join(str(i) for i in order)))
        lattice = tuple(vectors) + (None,) * (3 - len(vectors))
        if len(vectors) in (1, 2) and _frame_problem(lattice) is not None:
            rot = _rotation_for(vectors)
            if len(vectors) == 2:
                a, b = vectors
                lattice = ((_norm(a), 0.0, 0.0), (_dot(b, rot[0]), _dot(b, rot[1]), 0.0), None)
            else:
                lattice = ((_norm(vectors[0]), 0.0, 0.0), None, None)
            pos = tuple(_matvec(rot, p) for p in pos)
            if fields.get("velocities"):
                fields["velocities"] = tuple(_matvec(rot, v) for v in fields["velocities"])
            prov.append(("frame_rotation", canonical_json([list(r) for r in rot])))
        return cls(numbers=nums, positions=pos, lattice=lattice, provenance=tuple(prov), **fields)

    # -- ASE -------------------------------------------------------------------------------------

    def to_ase(self, vacuum: Optional[float] = None):
        """``ase.Atoms`` of this record; non-periodic cell vectors are zero, or with ``vacuum`` the
        canonical non-periodic axes get ``extent + vacuum`` (positions centered in that box).
        Records nothing on the structure (I3)."""
        try:
            import ase
            from ase import units
        except ImportError:
            raise ImportError(_ASE_NEEDED) from None
        flags = self.pbc
        cell = [list(v) if v is not None else [0.0, 0.0, 0.0] for v in self.lattice]
        positions = [list(p) for p in self.positions]
        if vacuum is not None:
            vacuum = float(vacuum)
            if not (math.isfinite(vacuum) and vacuum >= 0):
                raise ValueError("vacuum must be a finite number >= 0, got %r" % (vacuum,))
            for axis in range(3):
                if flags[axis]:
                    continue
                coords = [p[axis] for p in self.positions] or [0.0]
                lo, hi = min(coords), max(coords)
                length = (hi - lo) + vacuum
                cell[axis] = [0.0, 0.0, 0.0]
                cell[axis][axis] = length
                shift = (length - (hi - lo)) / 2.0 - lo
                for p in positions:
                    p[axis] += shift
        atoms = ase.Atoms(numbers=list(self.numbers), positions=positions, cell=cell, pbc=list(flags))
        if self.labels:
            atoms.new_array("labels", list(self.labels), dtype=object)
        if self.groups:
            atoms.new_array("groups", list(self.groups), dtype=object)
        if self.magmoms:
            atoms.set_initial_magnetic_moments(list(self.magmoms))
        if self.velocities:
            atoms.set_velocities([[x / units.fs for x in v] for v in self.velocities])
        return atoms

    @classmethod
    def from_ase(cls, atoms, *, pbc: PBC, **fields) -> "Structure":
        """Canonical ``Structure`` of ``atoms``; ``pbc`` is required and wins over ``atoms.pbc`` (I1).

        Labels, initial magnetic moments, velocities and groups are read only when ``atoms`` has the
        array; ``fields`` given here win over them.
        """
        try:
            from ase import units
        except ImportError:
            raise ImportError(_ASE_NEEDED) from None
        numbers = [int(z) for z in atoms.numbers]
        for z in numbers:
            if not 1 <= z <= 118:
                raise StructureError("I4: atomic number %d is not 1-118 (ASE dummy atoms have no Z)" % z)
        if "labels" not in fields and atoms.has("labels"):
            fields["labels"] = [str(x) for x in atoms.arrays["labels"]]
        if "groups" not in fields and atoms.has("groups"):
            fields["groups"] = [str(x) for x in atoms.arrays["groups"]]
        if "magmoms" not in fields and atoms.has("initial_magmoms"):
            mm = atoms.get_initial_magnetic_moments()
            if getattr(mm, "ndim", 1) != 1:
                raise StructureError("I7: non-collinear initial magnetic moments are not supported")
            fields["magmoms"] = [float(x) for x in mm]
        if "velocities" not in fields and atoms.has("momenta"):
            fields["velocities"] = [[float(x) * units.fs for x in v] for v in atoms.get_velocities()]
        cell = [[float(x) for x in row] for row in atoms.cell[:]]
        positions = [[float(x) for x in p] for p in atoms.positions]
        return cls.from_cell(numbers, positions, cell, pbc=pbc, **fields)

    # -- JSON ------------------------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {"numbers": list(self.numbers), "positions": [list(p) for p in self.positions],
                "lattice": [None if v is None else list(v) for v in self.lattice],
                "labels": list(self.labels), "magmoms": list(self.magmoms), "charge": self.charge,
                "n_unpaired": self.n_unpaired, "symmetry": self.symmetry.to_dict(),
                "velocities": [list(v) for v in self.velocities], "groups": list(self.groups),
                "bonds": [list(b) for b in self.bonds],
                "origin": None if self.origin is None else self.origin.to_dict(),
                "provenance": [list(p) for p in self.provenance]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Structure":
        """Inverse of ``to_dict`` (no canonicalization: the stored record is taken as it is)."""
        fields = _coerce_fields({k: d[k] for k in ("labels", "groups", "magmoms", "velocities",
                                                   "bonds", "charge", "n_unpaired", "provenance")
                                 if k in d})
        lattice = tuple(None if v is None else _vec3(v, "a lattice vector")
                        for v in d.get("lattice", (None, None, None)))
        sym = d.get("symmetry")
        origin = d.get("origin")
        return cls(numbers=tuple(operator.index(z) for z in d["numbers"]),
                   positions=tuple(_vec3(p, "a position") for p in d["positions"]),
                   lattice=lattice,
                   symmetry=SymmetryHint() if sym is None else SymmetryHint.from_dict(sym),
                   origin=None if origin is None else BuildRecord.from_dict(origin),
                   **fields)
