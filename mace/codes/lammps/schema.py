"""LAMMPS's own option specs (LAMMPS.md L0 LK3, rows C1-C8; PL-A).

The generic rows G1-G15 are P1-C's (``mace/calculations/md.py``, ``opt.py``); ``mace.codes.schema.specs_for``
keeps those whose setting ``defaults.manual_default`` resolves for the kind and appends ``specs_for_kind(kind)``.
Every LAMMPS-only value is a ``lammps.`` spec with ``scope="code"`` (decision 58, C12: every value adjustable):

- C1, C2: the van der Waals cutoff and switching width, the X19 rows ``ff.vdw_cutoff`` (12.5 Å) and
  ``ff.vdw_switch_width`` (1.5 Å), UFFCalculator's values (``mace/calculators/uff.py``);
- C3: the supercell (``None``: the writer's L6 rule, stretch 1.1, B4), and G3, the rule's stretch
  (``lammps.supercell_stretch``, ``None``: LAMMPS's ``BONDSTRETCH`` 1.1; PL-B, B4 "a" "adjustable");
- C4: the box margin on non-periodic faces (``None``: C1 + 2 Å, B3; larger than 0 Å, LC2);
- C5: box relaxation, bound to ``opt.cell_relax`` (manual ``False``); its two values read "atoms only" and
  "cell and atoms" ("in-plane cell and atoms" on a slab) on every surface (ruling 9, LC8); LAMMPS has no
  cell-only relaxation;
- C6: the box-relaxation pressure target (``None``: 0 GPa; refused on a known 2D structure, RS5), and G2,
  the pressure check's tolerance (``lammps.box_relax_pressure_tol``, the deviation row 0.05 GPa = 0.5 kbar; a
  second minimization runs above it, LC5, B5 "c"; PL-B);
- C7, C8: ``maxeval`` (``None``: 10 × ``min.max_steps``, D57) and the path-dump interval (``None``:
  max(1, ceil(``min.max_steps`` / 50)), ruling 8).

``default=None`` rows are derived by the writer (PL-B) and recorded with origin ``policy`` (LK3,
``provenance_settings(..., derived=...)``); the ``derived_*`` functions below are the rules. The gates follow
LAMMPS.md PLX-1: written as ``not (...)`` on the dimensionality, so a selection whose dimensionality is not known
yet (the CLI, a plan, ``tests/test_defaults_overridable.py``) still shows and accepts C3, C4 and C5; with the
structure known, the ``check_*`` functions refuse what does not apply (RS2, RS4, RS5).

The ``check_*`` targets see the resolved visible values without origins and refuse only on values. RS1 (a
supercell below the L6 rule) and RS6 (a user seed above 899000000) need the writer's rule and the value's origin;
they are PL-B's. Stdlib, ``mace.core`` and this package's ``capabilities`` only.
"""
import dataclasses
import functools
import math
from typing import Any, List, Mapping, Optional, Tuple

from mace.codes.lammps import capabilities as caps
from mace.core.options import Constraints, DefaultRule, OptionSpec, axis, field, not_
from mace.core.refusal import Refusal

CODE = "lammps"
#: C4's derived default adds this to C1 (PL L5: the box minimum is the cutoff + 2 Å; LAMMPS.md LC2)
MARGIN_PAD_A = 2.0
#: C7's derived default: maxeval = 10 × maxiter (D57, QL-DEV §8 Q13)
MAXEVAL_FACTOR = 10
#: C8's derived default: at most 50 path frames plus the first (ruling 8, PL-K's dump interval)
PATH_FRAMES = 50
#: C5's labels (ruling 9, LC8); LAMMPS has no "cell only" (doc fix_box_relax: the atoms move with the box)
ATOMS_ONLY = "atoms only"
CELL_AND_ATOMS = "cell and atoms"
IN_PLANE_CELL_AND_ATOMS = "in-plane cell and atoms"

_PERIODIC = not_(axis("dimensionality").eq(0))          # C3: every structure but a molecule
_NON_PERIODIC_FACES = not_(axis("dimensionality").eq(3))  # C4: a structure with a non-periodic face
_BOX_DIMS = not_(axis("dimensionality").in_(0, 1))       # C5: slabs and bulk


def derived_box_margin(vdw_cutoff: float) -> float:
    """C4's default: the vdW cutoff plus ``MARGIN_PAD_A`` (14.5 Å at the default cutoff)."""
    return float(vdw_cutoff) + MARGIN_PAD_A


def derived_maxeval(max_steps: int) -> int:
    """C7's default: ``MAXEVAL_FACTOR`` × ``min.max_steps``."""
    return MAXEVAL_FACTOR * int(max_steps)


def derived_min_dump_every(max_steps: int) -> int:
    """C8's default: max(1, ceil(``min.max_steps`` / ``PATH_FRAMES``)) iterations between path frames."""
    return max(1, math.ceil(int(max_steps) / PATH_FRAMES))


def relax_label(box_relax: bool, dimensionality: Optional[int] = None) -> str:
    """What a LAMMPS optimization moves, as every surface names it (ruling 9)."""
    if not box_relax:
        return ATOMS_ONLY
    return IN_PLANE_CELL_AND_ATOMS if dimensionality == 2 else CELL_AND_ATOMS


# --- checks (CODES §8 check_fn: (values, structure, ctx) -> refusals) ---------------------------------------------

def _refusal(reason: str, key: str, value: Any) -> Refusal:
    return Refusal(reason, axis=key, value=value, code=CODE, category="setting")


def check_vdw(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """RS3: the switching width must be smaller than the cutoff (the inner cutoff C1 - C2 stays positive)."""
    rc, w = values.get("lammps.vdw_cutoff"), values.get("lammps.vdw_switch_width")
    if rc is None or w is None or w < rc:
        return []
    return [_refusal(caps.rs3(w, rc), "lammps.vdw_switch_width", w)]


def check_supercell(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """RS2: a supercell is 1 along every non-periodic axis of the structure."""
    n = values.get("lammps.supercell")
    if n is None or structure is None:
        return []
    if any(not p and k != 1 for p, k in zip(structure.pbc, n)):
        return [_refusal(caps.rs2(structure.periodicity), "lammps.supercell", tuple(n))]
    return []


def check_box_margin(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """LC2: the margin's minimum is exclusive (0 Å loses atoms on a non-periodic face)."""
    m = values.get("lammps.box_margin")
    if m is None or m > 0:
        return []
    return [_refusal(caps.RS7, "lammps.box_margin", m)]


def check_box_relax(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """RS4: no box relaxation of a known 0D or 1D structure."""
    if values.get("lammps.box_relax") and structure is not None and structure.periodicity in (0, 1):
        return [_refusal(caps.RS4, "lammps.box_relax", True)]
    return []


def check_box_relax_pressure(values: Mapping[str, Any], structure: Any, ctx: Any) -> List[Refusal]:
    """RS5: a slab's box relaxation targets zero in-plane stress (LC4); a nonzero target is refused."""
    p = values.get("lammps.box_relax_pressure")
    if p is None or p == 0 or structure is None or structure.periodicity != 2:
        return []
    return [_refusal(caps.RS5, "lammps.box_relax_pressure", p)]


def _target(fn) -> str:
    return "%s:%s" % (__name__, fn.__name__)


# --- the specs (LK3 C1-C8, in table order) -------------------------------------------------------------------

_COMMON: Tuple[OptionSpec, ...] = (
    OptionSpec(key="lammps.vdw_cutoff", type="float", default=DefaultRule(setting="ff.vdw_cutoff"),
               constraints=Constraints(min=0), units="Å", scope="code", cli_flag="--lammps-vdw-cutoff",
               label="vdW cutoff", advanced=True, record=True,
               help="van der Waals cutoff of UFF's pair style (lj/charmm/coul/charmm outer cutoff)"),
    OptionSpec(key="lammps.vdw_switch_width", type="float", default=DefaultRule(setting="ff.vdw_switch_width"),
               constraints=Constraints(min=0), units="Å", scope="code", cli_flag="--lammps-vdw-switch-width",
               check_fn=_target(check_vdw), label="vdW switching width", advanced=True, record=True,
               help="width over which the van der Waals energy is switched off before the cutoff "
                    "(inner cutoff = cutoff minus this width)"),
    OptionSpec(key="lammps.supercell", type="triple_i", default=None, constraints=Constraints(min=1),
               scope="code", visible_when=_PERIODIC, cli_flag="--lammps-supercell",
               check_fn=_target(check_supercell), label="Supercell", advanced=True, record=True,
               help="copies of the cell along each axis (unset: the smallest supercell UFF's bonded terms need; "
                    "one copy along a non-periodic axis)"),
    OptionSpec(key="lammps.supercell_stretch", type="float", default=None, constraints=Constraints(min=1.0),
               scope="code", visible_when=_PERIODIC, cli_flag="--lammps-supercell-stretch",
               label="Supercell bond stretch", advanced=True, record=True,
               help="bond stretch the supercell rule allows for (unset: 1.1, LAMMPS's own bond stretch factor)"),
    OptionSpec(key="lammps.box_margin", type="float", default=None, constraints=Constraints(min=0), units="Å",
               scope="code", visible_when=_NON_PERIODIC_FACES, depends_on=("lammps.vdw_cutoff",),
               cli_flag="--lammps-box-margin", check_fn=_target(check_box_margin), label="Vacuum",
               advanced=True, record=True,
               help="space between the atoms and each non-periodic box face (unset: the vdW cutoff plus two Å; "
                    "larger than zero)"),
)

# C6 reads C5, an earlier field (S3); C7 and C8 depend on the generic min.max_steps, which specs_for lists first
_OPT: Tuple[OptionSpec, ...] = (
    OptionSpec(key="lammps.box_relax", type="bool", default=DefaultRule(setting="opt.cell_relax"), scope="code",
               visible_when=_BOX_DIMS, cli_flag="--lammps-box-relax", check_fn=_target(check_box_relax),
               label="Relax the box", record=True,
               help="what the optimization moves: off = atoms only; on = cell and atoms (the in-plane cell and "
                    "atoms for a slab); LAMMPS has no relaxation of the cell alone"),
    OptionSpec(key="lammps.box_relax_pressure", type="float", default=None, units="GPa", scope="code",
               visible_when=field("lammps.box_relax").true(), cli_flag="--lammps-box-relax-pressure",
               check_fn=_target(check_box_relax_pressure), label="Box pressure target",
               advanced=True, record=True,
               help="pressure target of the box relaxation (unset: zero; a slab always relaxes to zero "
                    "in-plane stress)"),
    OptionSpec(key="lammps.box_relax_pressure_tol", type="float",
               default=DefaultRule(setting="lammps.box_relax_pressure_tol"), constraints=Constraints(min=0),
               units="GPa", scope="code", visible_when=field("lammps.box_relax").true(),
               cli_flag="--lammps-box-relax-pressure-tol", label="Box pressure tolerance",
               advanced=True, record=True,
               help="largest deviation of the pressure from its target after the box relaxation before LAMMPS "
                    "minimizes once more (and MACE flags the run if it stays above)"),
    OptionSpec(key="lammps.maxeval", type="int", default=None, constraints=Constraints(min=1), scope="code",
               depends_on=("min.max_steps",), cli_flag="--lammps-maxeval", label="Max force evaluations",
               advanced=True, record=True,
               help="most force evaluations of the minimization (unset: ten times the minimization steps)"),
    OptionSpec(key="lammps.min_dump_every", type="int", default=None, constraints=Constraints(min=1),
               units="iterations", scope="code", depends_on=("min.max_steps",), cli_flag="--lammps-min-dump-every",
               label="Save path every", advanced=True, record=True,
               help="minimization iterations between saved path frames (unset: about fifty frames over the "
                    "minimization steps)"),
)

@functools.lru_cache(maxsize=None)
def magnetic_specs() -> Tuple[OptionSpec, ...]:
    """Magnetic order, drawn grayed with its reason (CODES §11 ``"grayed"``): a force field carries no spin, so no
    value is set, asked or recorded (MAG-SPEC §4.1). Built when asked: this module imports no ``mace.magnetic``."""
    from mace.magnetic import specs, texts
    return tuple(dataclasses.replace(s, record=False, grayed_reason=texts.GRAYED_LAMMPS)
                 for s in specs.option_specs("lammps") if s.key == "magnetic.order")


def specs_for_kind(kind: Optional[str]) -> Tuple[OptionSpec, ...]:
    """LAMMPS's own specs for a base kind: C1-C4 for SP, OPT and MD, then C5-C8 for OPT, then Magnetic order
    (grayed); ``()`` otherwise."""
    if kind in ("SP", "MD"):
        return _COMMON + magnetic_specs()
    if kind == "OPT":
        return _COMMON + _OPT + magnetic_specs()
    return ()
