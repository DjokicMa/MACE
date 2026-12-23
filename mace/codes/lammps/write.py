"""The LAMMPS writer: the data file, the input script and the run record (LAMMPS.md L1, L4-L8, LK37; PL-B).

``write_input(backend, calc, work_dir, *, structure, parent, job_name)`` writes ``<job>.lmp``, ``<job>.data`` and
``<job>.mace.json`` and returns them in that order. Every refusal is raised as ``RefusedError`` before any file
exists (B3): ``offer()`` first (a model-coverage refusal becomes every untyped atom's RT1, PLX-12), then the option
checks ``validate`` runs with the structure (RS2-RS5, RS7), then the writer's own (RS1, RS6, and the MD intent's
gaps through ``md_gaps``: RL5-RL7 for the ensemble). An unlisted velocity distribution, minimizer or thermostat never
reaches the writer: the static choice specs refuse it in that ``validate`` with the codec's text (UX-3), so the
writer has no RN1/RN2 check of its own (``capabilities.rn1``/``rn2`` keep the texts).

**Geometry (L4-L6).** UFF typing runs once on the input cell (``uff_types.topology``, the typing precheck's path);
the supercell follows LK12 (``n_i = max(1, ceil(2 k r_max s / w_i))``, s the resolved stretch, LAMMPS's
``BONDSTRETCH`` 1.1 by default, w_i the perpendicular widths of the input cell) and LK14 (atom id
``c N + i + 1``, copies in ``ase.Atoms.repeat`` order, each input-cell term copied M times with its partner copy
``(c + s) mod n``). The frame follows LK10: a left-handed supercell flips c, the tilts are reduced (basis U) with
the snap rule, R puts a along x and b in xy, and every atom is wrapped into the written box (W recorded).
Boundaries and the box follow LK11 (``p p p`` / ``p p m`` / ``p m m`` / ``m m m``; non-periodic faces at the atoms'
extent plus the margin C4). R, U, the box and the positions are plain Python floats, so the written text does not
depend on the BLAS build.

**Styles (L7).** One atom type per UFF label in order of first appearance (masses ``ase.data.atomic_masses`` at
``.10g``); one coefficient type per distinct written coefficient text. Bonds ``harmonic`` (K = k kappa / 2), angles
``fourier`` or ``cosine/periodic`` (C = K kappa / 2, B = +1, -1, -1, +1 for n = 1-4; ``hybrid`` only when both
occur), torsions ``harmonic`` (K = V kappa / 2, d = -c_t), inversions ``fourier`` (one improper per center, atoms
(j, a, b, c) of its first entry, ``all 1``), van der Waals ``lj/charmm/coul/charmm`` with every ``pair_coeff i j``
(epsilon = D_ij kappa, sigma = x_ij / 2^(1/6)); kappa = ``KCAL_MOL_TO_EV``. Every coefficient is in the input
script, none in the data file; an empty section and its style are not written.

**Script (L8).** The LK22 head and tail; OPT with ``min_modify norm`` (G12) and, for a box relaxation, LC5's check
written with LAMMPS variables: after the first ``minimize`` the largest |P_ii - P_target| over the periodic axes in
bar is printed as ``MACE box relax: max deviation <x> bar``, a second ``minimize`` runs when it exceeds
``lammps.box_relax_pressure_tol`` (GPa x 1e4), and the line is printed again (PL-C reads the two lines). MD values
come only from ``calc.settings`` (PLX-3); only the ensemble is read from ``calc.md``.

**Record (LK4, LK5, L13).** The sidecar is ``canonical_json({"schema": 1, "run": ..., "material_id",
"periodicity", "lammps": <LK5>})``; the run's ``options`` are the caller's map with each writer-derived value
(C3, C4, C6, C7, C8, the stretch) filled with origin ``policy`` (``schema.provenance_settings(..., derived=...)``).

**Children (LK37, LC9).** ``parent_values`` and ``supercell_ask`` are the recompute rule the builders of a same-code
child's ``parent_values`` call (QL-H1b's ``mace convert <run>``, PX's planner).

Imports: the standard library, ``mace``, ``mace.core``, ``mace.codes`` and this package at module level;
``mace.calculators`` (numpy) and ASE inside the functions that type, map or weigh atoms.
"""
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import mace
from mace.codes import schema as _schema
from mace.codes.base import offer
from mace.codes.lammps import capabilities as caps
from mace.codes.lammps import schema as lschema
from mace.codes.lammps import uff_types
from mace.constants import CALORIE_J
from mace.core.calc_types import base_kind
from mace.core.calculation import intent_of
from mace.core.dynamics import MDIntent, md_gaps
from mace.core.handoff import Ask
from mace.core.identity import canonical_json, freeze, short_hash, structure_fingerprint
from mace.core.options import ResolvedDefault
from mace.core.refusal import Refusal, RefusedError
from mace.core.run import RunRecord
from mace.core.selection import OfferContext, PartialSelection
from mace.core.units import BAR_TO_GPA, KJ_MOL_TO_EV

CODE = "lammps"
DEFAULT_JOB = "lammps"
#: LK18: eV per kcal/mol from MACE's constants (uff.py converts with ASE's kcal/mol: 7.87e-9 relative apart, X8)
KCAL_MOL_TO_EV = CALORIE_J * KJ_MOL_TO_EV
#: LK12, LC3: LAMMPS's own ``#define BONDSTRETCH 1.1`` (src/domain.cpp:48@stable_2Aug2023_update2)
SUPERCELL_STRETCH = 1.1
#: LK10: a tilt within this fraction of the box length of +-half the length is written as exactly +-half
SNAP = 1e-12
#: G6 (CON-FIX-1 AL-4): s_L = 1 + (s mod SEED_SPAN) keeps s_L + rank <= 900000000 for up to 1e6 ranks
SEED_SPAN = 899000000
PAD = 16
VELOCITY_DIST = {"maxwell-boltzmann": "gaussian", "uniform": "uniform"}
#: LK19: cosine/periodic's B for the UFF orders n = 1-4
COSINE_B = {1: 1, 2: -1, 3: -1, 4: 1}
#: LK20 row 4: improper_fourier signs cos(omega) at a pyramidal group-15 center, uff.py does not
GROUP15 = frozenset({7, 15, 33, 51, 83})
FINAL_THERMO = ("step", "pe", "evdwl", "ebond", "eangle", "edihed", "eimp", "press", "pxx", "pyy", "pzz", "pxy",
                "pxz", "pyz", "vol")
OPT_THERMO = ("step", "pe", "evdwl", "ebond", "eangle", "edihed", "eimp", "fmax", "fnorm", "press", "vol")
MD_THERMO = ("step", "time", "temp", "pe", "ke", "etotal", "press", "vol", "density", "evdwl", "ebond", "eangle",
             "edihed", "eimp")
DUMP_COLUMNS = ("id", "type", "element", "x", "y", "z", "ix", "iy", "iz", "fx", "fy", "fz")
MD_DUMP_COLUMNS = DUMP_COLUMNS[:9]
BOUNDARY = {3: "p p p", 2: "p p m", 1: "p m m", 0: "m m m"}
_GIVEN = ("user", "parent", "parent-mapped")
#: the derived values a same-code child recomputes unless the user set them on the parent (LK37, B6 "a"), and the MD
#: seed, drawn anew for each run unless the user set it (the LAMMPS contract, G6: drawn by the final validate)
DERIVED_KEYS = ("lammps.supercell", "lammps.box_margin", "lammps.maxeval", "lammps.min_dump_every",
                "lammps.supercell_stretch", "md.seed")


def _fmt(x: float) -> str:
    """``format(x, ".15g")`` (LK10, LK19), with a negative zero written as 0."""
    text = format(float(x), ".15g")
    return "0" if text == "-0" else text


#: the data file of an input MACE wrote and nobody changed while ``mace convert`` writes it again as a new calculation
#: of its structure (``carried``), else None
_OWN_DATA: List[Optional[str]] = [None]


def carried(path):
    """A context in which the box and atom lines of the data file are those of the data file beside the input
    ``path`` wherever the written value equals the printed one, an atom written in another periodic image of the same
    site included (no second wrap); every other value is formatted. ``mace convert`` opens it for an input MACE wrote
    and nobody changed (``cli._carried``)."""
    import contextlib

    @contextlib.contextmanager
    def held():
        _OWN_DATA[0] = Path(path).with_suffix(".data").read_text(encoding="utf-8")
        try:
            yield
        finally:
            _OWN_DATA[0] = None
    return held()


def _own_data(n_atoms: int) -> Tuple[Dict[str, str], List[Tuple[str, List[str]]]]:
    """The carried data file's box texts ``{key: text}`` and atoms ``[(type, [x, y, z texts])]`` in id order (empty
    when their count is not ``n_atoms``); ``({}, [])`` when none is carried."""
    text = _OWN_DATA[0]
    if not text:
        return {}, []
    box: Dict[str, str] = {}
    atoms: List[Tuple[str, List[str]]] = []
    section = None
    for line in text.splitlines():
        words = line.split()
        if len(words) == 4 and words[2:] in (["xlo", "xhi"], ["ylo", "yhi"], ["zlo", "zhi"]):
            box[words[2]], box[words[3]] = words[0], words[1]
        elif len(words) == 6 and words[3:] == ["xy", "xz", "yz"]:
            box.update(xy=words[0], xz=words[1], yz=words[2])
        elif line and not line[0].isdigit():
            section = line.strip()
        elif section == "Atoms # full" and len(words) == 7:
            atoms.append((words[2], words[4:7]))
    return box, (atoms if len(atoms) == n_atoms else [])


def _kept(text: Optional[str], x: float) -> str:
    """``text`` (the carried data file's own) when it prints ``x`` to its last digit, else ``_fmt(x)``."""
    if text is not None:
        try:
            if abs(float(text) - x) <= 1e-12 * max(1.0, abs(x)):
                return text
        except ValueError:
            pass
    return _fmt(x)


def _same_site(texts: Sequence[str], p: Sequence[float], box: Mapping[str, float], periodicity: int) -> bool:
    """True when the carried atom's position ``texts`` is ``p``, or ``p`` moved by whole box vectors along the
    periodic axes (the same site in another periodic image)."""
    try:
        d = [float(t) - x for t, x in zip(texts, p)]
        lx, ly, lz = box["xhi"] - box["xlo"], box["yhi"] - box["ylo"], box["zhi"] - box["zlo"]
        f3 = d[2] / lz
        f2 = (d[1] - box["yz"] * f3) / ly
        f1 = (d[0] - box["xy"] * f2 - box["xz"] * f3) / lx
    except (ValueError, ZeroDivisionError):
        return False
    return all(abs(f - (round(f) if k < periodicity else 0)) <= 1e-11 for k, f in enumerate((f1, f2, f3)))


def _cmd(name: str, *args: Any) -> str:
    """One input-script command, its name padded to 16 characters (LK22)."""
    return name.ljust(PAD) + " ".join(str(a) for a in args)


def _refusal(reason: str, axis: str, value: Any = None) -> Refusal:
    return Refusal(reason, axis=axis, value=value, code=CODE, category="setting")


# --- vectors (plain floats) -------------------------------------------------------------------------------------

def _add(u, v):
    return [u[0] + v[0], u[1] + v[1], u[2] + v[2]]


def _sub(u, v):
    return [u[0] - v[0], u[1] - v[1], u[2] - v[2]]


def _scale(u, s):
    return [u[0] * s, u[1] * s, u[2] * s]


def _dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _cross(u, v):
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def _norm(u):
    return math.sqrt(_dot(u, u))


def _shifted(structure, j: int, shift) -> List[float]:
    """Atom j's position plus the lattice translation ``shift`` (periodic axes only)."""
    p = list(structure.positions[j])
    for a, v in enumerate(structure.lattice):
        if v is not None and shift[a]:
            p = _add(p, _scale(list(v), shift[a]))
    return p


# --- the supercell rule (L6) ------------------------------------------------------------------------------------

def bonded_extent(structure, topo) -> Tuple[float, int]:
    """(r_max, k): the longest bonded displacement of the input-cell topology (Å) and the bonds per term of its
    longest term kind (3 with torsions, 2 with angles or inversions, 1 with bonds only, 0 without bonds; LK12)."""
    r_max = 0.0
    for i, j, s, _ in topo.bonds:
        r_max = max(r_max, _norm(_sub(_shifted(structure, j, s), list(structure.positions[i]))))
    k = 3 if topo.torsions else 2 if (topo.angles or topo.inversions) else 1 if topo.bonds else 0
    return r_max, k


def widths(structure) -> List[Optional[float]]:
    """The perpendicular width of the cell along each periodic axis (LK12: 3D V/|a_j x a_k|, 2D |a x b| over the
    other in-plane length, 1D |a|); ``None`` on a non-periodic axis."""
    lat = [None if v is None else list(v) for v in structure.lattice]
    d = structure.periodicity
    if d == 3:
        vol = abs(_dot(lat[0], _cross(lat[1], lat[2])))
        return [vol / _norm(_cross(lat[(i + 1) % 3], lat[(i + 2) % 3])) for i in range(3)]
    if d == 2:
        area = _norm(_cross(lat[0], lat[1]))
        return [area / _norm(lat[1]), area / _norm(lat[0]), None]
    if d == 1:
        return [_norm(lat[0]), None, None]
    return [None, None, None]


#: a ratio this far above an integer is that integer: a millionth of a copy comes from a CIF's printed digits (the
#: suite's hBN at stretch 1.0: 4.0000000008), not from a need for one more copy
SUPERCELL_SLACK = 1e-6


def supercell_rule(structure, topo, stretch: float = SUPERCELL_STRETCH) -> Tuple[int, int, int]:
    """LK12: ``n_i = max(1, ceil(2 k r_max s / w_i))`` on periodic axes, 1 on the others (the ceiling of the
    ratio less ``SUPERCELL_SLACK``)."""
    r_max, k = bonded_extent(structure, topo)
    return tuple(1 if w is None else max(1, math.ceil(2.0 * k * r_max * float(stretch) / w - SUPERCELL_SLACK))
                 for w in widths(structure))


def _copies(n) -> List[Tuple[int, int, int]]:
    """The supercell copies in ``ase.Atoms.repeat`` order: c = (c1 n2 + c2) n3 + c3 (LK14)."""
    return [(c1, c2, c3) for c1 in range(n[0]) for c2 in range(n[1]) for c3 in range(n[2])]


# --- the frame and the box (L4, L5) -----------------------------------------------------------------------------

class Frame:
    """The written frame of a supercell: rotation R (rows), basis U, ``flip_c``, the box and the written atoms."""

    def __init__(self):
        self.rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.basis = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.flip_c = False
        self.box: Dict[str, float] = {}
        self.triclinic = False
        self.positions: List[List[float]] = []
        self.wrap: List[List[int]] = []


def _snap(t: float, length: float) -> float:
    half = length / 2.0
    return math.copysign(half, t) if abs(abs(t) - half) <= SNAP * length else t


def _reduce_3d(a, b, c, U):
    """LK10 step 3: b -= k a, c -= k b, c -= k a until |xy|, |xz| <= lx/2 and |yz| <= ly/2 (U follows)."""
    for _ in range(100):
        changed = False
        lx = _norm(a)
        e1 = _scale(a, 1.0 / lx)
        xy = _dot(b, e1)
        if abs(xy) > (0.5 + SNAP) * lx:
            k = round(xy / lx)
            b = _sub(b, _scale(a, k))
            U[1] = [U[1][i] - k * U[0][i] for i in range(3)]
            changed = True
        bp = _sub(b, _scale(e1, _dot(b, e1)))
        ly = _norm(bp)
        e2 = _scale(bp, 1.0 / ly)
        yz = _dot(c, e2)
        if abs(yz) > (0.5 + SNAP) * ly:
            k = round(yz / ly)
            c = _sub(c, _scale(b, k))
            U[2] = [U[2][i] - k * U[1][i] for i in range(3)]
            changed = True
        xz = _dot(c, e1)
        if abs(xz) > (0.5 + SNAP) * lx:
            k = round(xz / lx)
            c = _sub(c, _scale(a, k))
            U[2] = [U[2][i] - k * U[0][i] for i in range(3)]
            changed = True
        if not changed:
            break
    return a, b, c


def _bounds(values: Sequence[float], margin: float) -> Tuple[float, float]:
    return min(values) - margin, max(values) + margin


def build_frame(structure, n, positions: List[List[float]], margin: float) -> Frame:
    """LK10 and LK11 for the supercell of ``structure`` (``positions`` in the canonical frame)."""
    fr = Frame()
    d = structure.periodicity
    lat = [None if v is None else _scale(list(v), n[i]) for i, v in enumerate(structure.lattice)]
    box = {"xlo": 0.0, "xhi": 0.0, "ylo": 0.0, "yhi": 0.0, "zlo": 0.0, "zhi": 0.0, "xy": 0.0, "xz": 0.0, "yz": 0.0}
    if d == 3:
        a, b, c = lat
        if _dot(a, _cross(b, c)) < 0:
            fr.flip_c = True
            c = _scale(c, -1.0)
        a, b, c = _reduce_3d(a, b, c, fr.basis)
        e1 = _scale(a, 1.0 / _norm(a))
        bp = _sub(b, _scale(e1, _dot(b, e1)))
        e2 = _scale(bp, 1.0 / _norm(bp))
        e3 = _cross(e1, e2)
        fr.rotation = [e1, e2, e3]
        lx, xy, ly = _dot(a, e1), _dot(b, e1), _dot(b, e2)
        xz, yz, lz = _dot(c, e1), _dot(c, e2), _dot(c, e3)
        xy, xz, yz = _snap(xy, lx), _snap(xz, lx), _snap(yz, ly)
        box.update(xhi=lx, yhi=ly, zhi=lz, xy=xy, xz=xz, yz=yz)
        fr.triclinic = True
        for p in positions:
            x, y, z = _dot(e1, p), _dot(e2, p), _dot(e3, p)
            f3 = z / lz
            f2 = (y - yz * f3) / ly
            f1 = (x - xy * f2 - xz * f3) / lx
            w = [math.floor(f1), math.floor(f2), math.floor(f3)]
            fr.wrap.append(w)
            fr.positions.append([x - w[0] * lx - w[1] * xy - w[2] * xz, y - w[1] * ly - w[2] * yz, z - w[2] * lz])
    elif d == 2:
        a, b = lat[0], lat[1]
        lx = a[0]
        if abs(b[0]) > (0.5 + SNAP) * lx:
            k = round(b[0] / lx)
            b = _sub(b, _scale(a, k))
            fr.basis[1] = [fr.basis[1][i] - k * fr.basis[0][i] for i in range(3)]
        xy, ly = _snap(b[0], lx), b[1]
        zlo, zhi = _bounds([p[2] for p in positions], margin)
        box.update(xhi=lx, yhi=ly, zlo=zlo, zhi=zhi, xy=xy)
        fr.triclinic = True
        for p in positions:
            f2 = p[1] / ly
            f1 = (p[0] - xy * f2) / lx
            w = [math.floor(f1), math.floor(f2), 0]
            fr.wrap.append(w)
            fr.positions.append([p[0] - w[0] * lx - w[1] * xy, p[1] - w[1] * ly, p[2]])
    elif d == 1:
        lx = lat[0][0]
        ylo, yhi = _bounds([p[1] for p in positions], margin)
        zlo, zhi = _bounds([p[2] for p in positions], margin)
        box.update(xhi=lx, ylo=ylo, yhi=yhi, zlo=zlo, zhi=zhi)
        for p in positions:
            w = [math.floor(p[0] / lx), 0, 0]
            fr.wrap.append(w)
            fr.positions.append([p[0] - w[0] * lx, p[1], p[2]])
    else:
        for axis, (lo, hi) in zip("xyz", (_bounds([p[k] for p in positions], margin) for k in range(3))):
            box[axis + "lo"], box[axis + "hi"] = lo, hi
        fr.wrap = [[0, 0, 0] for _ in positions]
        fr.positions = [list(p) for p in positions]
    fr.box = {k: float(_fmt(v)) for k, v in box.items()}
    return fr


# --- the style mapping (L7) -------------------------------------------------------------------------------------

class StyleMap:
    """The LAMMPS types, coefficient types and terms of a supercell (LK19)."""

    def __init__(self):
        self.labels: List[str] = []                 # UFF label per atom type, in order of first appearance
        self.atom_type: List[int] = []              # per input atom
        self.pair: List[Tuple[int, int, str, str]] = []
        self.coeffs: Dict[str, Dict[Tuple[str, ...], int]] = {k: {} for k in ("bond", "angle", "dihedral",
                                                                               "improper")}
        self.input_terms: Dict[str, List[Tuple[int, Tuple]]] = {k: [] for k in ("bond", "angle", "dihedral",
                                                                                "improper")}
        self.improper_sign_mismatch = False

    def type_of(self, kind: str, text: Tuple[str, ...]) -> int:
        table = self.coeffs[kind]
        if text not in table:
            table[text] = len(table) + 1
        return table[text]


def _angle_deg(u, v) -> float:
    c = _dot(u, v) / (_norm(u) * _norm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def map_styles(structure, topo) -> StyleMap:
    """Every coefficient from ``uff.Terms`` (the parameters ``mace calc`` uses) with its LK19 factor."""
    from mace.calculators import uff, uff_typing
    terms = uff.Terms(topo, structure.numbers)
    tab = uff_typing.table(topo.mode)
    kappa = KCAL_MOL_TO_EV
    m = StyleMap()
    for t in topo.types:
        if t not in m.labels:
            m.labels.append(t)
    m.atom_type = [m.labels.index(t) + 1 for t in topo.types]
    for a in range(len(m.labels)):
        for b in range(a, len(m.labels)):
            ta, tb = tab[m.labels[a]], tab[m.labels[b]]
            x = math.sqrt(ta[2] * tb[2])
            d = math.sqrt(ta[3] * tb[3])
            m.pair.append((a + 1, b + 1, _fmt(d * kappa), _fmt(x / 2.0 ** (1.0 / 6.0))))
    zero = (0, 0, 0)
    found: Dict[str, List[Tuple[Tuple, Tuple[str, ...]]]] = {k: [] for k in m.input_terms}
    for n, (i, j, s, _) in enumerate(topo.bonds):
        text = (_fmt(0.5 * float(terms.b_k[n]) * kappa), _fmt(float(terms.b_r0[n])))
        found["bond"].append((((i, zero), (j, tuple(s))), text))
    for n, (a, b, c, sa, sc) in enumerate(topo.angles):
        order, K = int(terms.a_order[n]), float(terms.a_K[n])
        if order == 0:
            text = ("fourier", _fmt(K * kappa), _fmt(float(terms.a_C0[n])), _fmt(float(terms.a_C1[n])),
                    _fmt(float(terms.a_C2[n])))
        else:
            text = ("cosine/periodic", _fmt(K * kappa / 2), str(COSINE_B[order]), str(order))
        ends = sorted([(a, tuple(sa)), (c, tuple(sc))])          # an angle reads the same from either end
        found["angle"].append(((ends[0], (b, zero), ends[1]), text))
    for (i, j, k, l, si, sk, sl, V, nn, ct) in topo.torsions:
        text = (_fmt(float(V) / 2 * kappa), str(-int(round(float(ct)))), str(int(nn)))
        found["dihedral"].append((((i, tuple(si)), (j, zero), (k, tuple(sk)), (l, tuple(sl))), text))
    seen = set()
    for (i, j, k, l, si, sk, sl, K, c0, c1, c2) in topo.inversions:
        if j in seen:
            continue
        seen.add(j)
        text = (_fmt(float(K) * kappa), _fmt(float(c0)), _fmt(float(c1)), _fmt(float(c2)), "1")
        # one improper per center (all 1 takes the three axes, improper_fourier.cpp); its neighbors sorted
        nb = sorted((x, tuple(sx)) for x, sx in topo.neighbors[j])
        found["improper"].append((((j, zero),) + tuple(nb), text))
        if structure.numbers[j] in GROUP15:
            center = list(structure.positions[j])
            arms = [_sub(_shifted(structure, x, sx), center) for x, sx in topo.neighbors[j]]
            if any(_angle_deg(arms[p], arms[q]) < 90.0 for p in range(len(arms)) for q in range(p + 1, len(arms))):
                m.improper_sign_mismatch = True
    # a canonical order (center first), so the written file does not depend on the neighbor search's order
    center = {"bond": lambda t: t, "angle": lambda t: (t[1], t[0], t[2]),
              "dihedral": lambda t: (t[1], t[2], t[0], t[3]), "improper": lambda t: t}
    for kind, items in found.items():
        for members, text in sorted(items, key=lambda it: center[kind](it[0])):
            m.input_terms[kind].append((m.type_of(kind, text), members))
    return m


def supercell_terms(m: StyleMap, n, n_atoms: int) -> Dict[str, List[Tuple[int, ...]]]:
    """Each input-cell term copied once per copy c, its atoms at copy (c + shift) mod n (LK14)."""
    copies = _copies(n)
    index = {c: q for q, c in enumerate(copies)}

    def atom(c, i, s):
        p = ((c[0] + s[0]) % n[0], (c[1] + s[1]) % n[1], (c[2] + s[2]) % n[2])
        return index[p] * n_atoms + i + 1
    out: Dict[str, List[Tuple[int, ...]]] = {}
    for kind, terms in m.input_terms.items():
        out[kind] = [(t,) + tuple(atom(c, i, s) for i, s in members) for c in copies for t, members in terms]
    return out


# --- the data file ----------------------------------------------------------------------------------------------

_SECTIONS = (("bond", "bonds", "Bonds"), ("angle", "angles", "Angles"), ("dihedral", "dihedrals", "Dihedrals"),
             ("improper", "impropers", "Impropers"))


def data_text(job: str, structure, n, fr: Frame, m: StyleMap, terms, masses: Sequence[str]) -> str:
    """The data file (doc ``read_data``): counts, box, Masses, Atoms # full, and the non-empty term sections."""
    n_atoms = len(fr.positions)
    out = ["# MACE %s LAMMPS data: %s (%dD, supercell %d %d %d)" % (mace.__version__, job, structure.periodicity,
                                                                    n[0], n[1], n[2]), ""]
    out.append("%d atoms" % n_atoms)
    for kind, word, _ in _SECTIONS:
        if terms[kind]:
            out.append("%d %s" % (len(terms[kind]), word))
    out.append("%d atom types" % len(m.labels))
    for kind, word, _ in _SECTIONS:
        if terms[kind]:
            out.append("%d %s types" % (len(m.coeffs[kind]), word[:-1]))
    b = fr.box
    own_box, own_atoms = _own_data(n_atoms)        # an unchanged input written again: its own text (``carried``)

    def k(key: str) -> str:
        return _kept(own_box.get(key), b[key])
    out += ["", "%s %s xlo xhi" % (k("xlo"), k("xhi")), "%s %s ylo yhi" % (k("ylo"), k("yhi")),
            "%s %s zlo zhi" % (k("zlo"), k("zhi"))]
    if fr.triclinic:
        out.append("%s %s %s xy xz yz" % (k("xy"), k("xz"), k("yz")))
    out += ["", "Masses", ""]
    out += ["%d %s # %s" % (t + 1, masses[t], label) for t, label in enumerate(m.labels)]
    out += ["", "Atoms # full", ""]
    per_cell = len(structure.numbers)
    for q, p in enumerate(fr.positions):
        t = m.atom_type[q % per_cell]
        xyz = [_fmt(p[0]), _fmt(p[1]), _fmt(p[2])]
        if own_atoms and own_atoms[q][0] == str(t):
            texts = own_atoms[q][1]
            xyz = texts if _same_site(texts, p, b, structure.periodicity) else [_kept(s, x) for s, x in zip(texts, p)]
        out.append("%d %d %d 0 %s %s %s" % ((q + 1, q // per_cell + 1, t) + tuple(xyz)))
    for kind, _, title in _SECTIONS:
        if terms[kind]:
            out += ["", title, ""]
            out += ["%d %s" % (q + 1, " ".join(str(x) for x in term)) for q, term in enumerate(terms[kind])]
    return "\n".join(out) + "\n"


# --- the input script (L8) --------------------------------------------------------------------------------------

def _thermo(columns: Sequence[str]) -> List[str]:
    """``thermo_style custom`` and its two ``thermo_modify`` lines (the header names are the keywords, LK22)."""
    return [_cmd("thermo_style", "custom", *columns), _cmd("thermo_modify", "format", "float", "%.15g"),
            _cmd("thermo_modify", *[w for c in columns for w in ("colname", c, c)])]


def _bar(gpa: float) -> float:
    return float(gpa) / BAR_TO_GPA


def _deviation(var: str, keyword: str, target: str) -> str:
    """``variable <var> equal abs(<keyword> - target)`` with the target's sign folded in (one formula word)."""
    if target == "0":
        formula = "abs(%s)" % keyword
    elif target.startswith("-"):
        formula = "abs(%s+%s)" % (keyword, target[1:])
    else:
        formula = "abs(%s-%s)" % (keyword, target)
    return _cmd("variable", var, "equal", formula)


def _larger(var: str, a: str, b: str) -> str:
    return _cmd("variable", var, "equal", "(v_{a}>=v_{b})*v_{a}+(v_{a}<v_{b})*v_{b}".format(a=a, b=b))


def box_check(d: int, target: str, tol: str, minimize: str) -> List[str]:
    """LC5 (B5 "c") in LAMMPS variables: the largest |P_ii - P_target| over the periodic axes (bar) after the first
    ``minimize``, a second ``minimize`` when it exceeds ``tol``, and the value printed after each (doc ``variable``:
    thermo keywords are current after a run; doc ``if``, ``print``) [PL-HP1 H7]."""
    if d == 3:
        out = [_deviation("mace_dx", "pxx", target), _deviation("mace_dy", "pyy", target),
               _deviation("mace_dz", "pzz", target), _larger("mace_dxy", "mace_dx", "mace_dy"),
               _larger("mace_dev", "mace_dxy", "mace_dz")]
    else:
        out = [_deviation("mace_dx", "pxx", "0"), _deviation("mace_dy", "pyy", "0"),
               _larger("mace_dev", "mace_dx", "mace_dy")]
    report = _cmd("print", '"MACE box relax: max deviation ${mace_dev} bar"')
    return out + [report, _cmd("if", '"${mace_dev} > %s" then "%s"' % (tol, minimize)), report]


def frozen_dof(dimensionality: int, n_atoms: int) -> int:
    """The degrees of freedom that no motion ever fills in a run without random forces (``fix nvt``), which its
    temperatures must leave out (``compute_modify extra/dof``). ``fix nvt`` only scales the velocities, so what the start
    sets to zero stays zero: the total momentum (3, LAMMPS's own count, ``compute_modify.rst:38-43``), the angular
    momentum of a molecule (3 more; 2 atoms: 2 more, nothing turns about their line) and of a chain about its axis (1
    more). Counted all the same, their heat goes to the vibrations: a molecule of 10 atoms runs at 335 K for 298.15 K.
    A slab and a crystal have no axis to turn about. Langevin's random forces move and turn everything: 0."""
    if n_atoms < 2 or dimensionality > 1:
        return 3
    return 4 if dimensionality == 1 else min(6, 2 * n_atoms + 1)


def script_text(job: str, calc, structure, n, m: StyleMap, terms, elements: Sequence[str], w: Mapping[str, Any]
                ) -> str:
    """The input script (LK22): head, the body of the kind, the final block."""
    kind = base_kind(calc.calc_type)
    d = structure.periodicity
    out = ["# MACE %s LAMMPS input: %s (%s, %s, %dD, supercell %d %d %d)"
           % (mace.__version__, job, kind, w["forcefield"], d, n[0], n[1], n[2]),
           _cmd("units", "metal"), _cmd("atom_style", "full"), _cmd("boundary", BOUNDARY[d]),
           _cmd("read_data", job + ".data"),
           _cmd("pair_style", "lj/charmm/coul/charmm", _fmt(w["r_in"]), _fmt(w["r_c"]))]
    out += [_cmd("pair_coeff", i, j, eps, sig) for i, j, eps, sig in m.pair]
    if terms["bond"]:
        out.append(_cmd("bond_style", "harmonic"))
        out += [_cmd("bond_coeff", t, *text) for text, t in m.coeffs["bond"].items()]
    if terms["angle"]:
        styles = sorted({text[0] for text in m.coeffs["angle"]}, key=("fourier", "cosine/periodic").index)
        hybrid = len(styles) == 2
        out.append(_cmd("angle_style", *(["hybrid"] + styles if hybrid else styles)))
        out += [_cmd("angle_coeff", t, *(text if hybrid else text[1:])) for text, t in m.coeffs["angle"].items()]
    if terms["dihedral"]:
        out.append(_cmd("dihedral_style", "harmonic"))
        out += [_cmd("dihedral_coeff", t, *text) for text, t in m.coeffs["dihedral"].items()]
    if terms["improper"]:
        out.append(_cmd("improper_style", "fourier"))
        out += [_cmd("improper_coeff", t, *text) for text, t in m.coeffs["improper"].items()]
    out.append(_cmd("special_bonds", "lj", "0.0", "0.0", "1.0"))
    sort = ("sort", "id", "element") + tuple(elements) + ("format", "float", "%.15g")
    if kind == "OPT":
        every = str(w["min_dump_every"])
        args = (_fmt(w["energy_tol"]), _fmt(w["force_tol"]), str(w["max_steps"]), str(w["maxeval"]))
        minimize = " ".join(("minimize",) + args)          # the command the box check's if runs again
        out += [_cmd("min_style", w["algorithm"]), _cmd("min_modify", "norm", w["force_norm"])]
        if w["box_relax"]:
            if d == 3:
                out.append(_cmd("fix", "mace_relax", "all", "box/relax", "tri", _fmt(w["pressure_bar"])))
            else:
                out.append(_cmd("fix", "mace_relax", "all", "box/relax", "x", "0.0", "y", "0.0", "xy", "0.0",
                                "couple", "none"))
        out += _thermo(OPT_THERMO) + [
            _cmd("thermo", every),
            _cmd("dump", "mace_traj", "all", "custom", every, job + ".lammpstrj", *DUMP_COLUMNS),
            _cmd("dump_modify", "mace_traj", *sort), _cmd("minimize", *args)]
        if w["box_relax"]:
            out += box_check(d, _fmt(w["pressure_bar"]), _fmt(w["tol_bar"]), minimize)
        out.append(_cmd("undump", "mace_traj"))
        if w["box_relax"]:
            out.append(_cmd("unfix", "mace_relax"))
    elif kind == "MD":
        md = w["md"]
        t = _fmt(md.temperature_k)
        langevin = md.thermostat == "langevin"
        damp = _fmt(1.0 / w["friction"] / 1000.0)
        stride = str(md.stride)
        out.append(_cmd("timestep", _fmt(md.timestep_fs / 1000.0)))
        velocity = ["all", "create", t, w["seed_lammps"], "dist", VELOCITY_DIST[w["velocity"]], "mom", "yes", "rot",
                    "yes" if d == 0 or (d == 1 and not langevin) else "no"]      # a chain would keep its spin
        frozen = frozen_dof(d, len(structure.numbers) * n[0] * n[1] * n[2])
        if langevin:
            out += [_cmd("compute_modify", "thermo_temp", "extra/dof", "0"),
                    _cmd("velocity", *(velocity + ["temp", "thermo_temp"])),
                    _cmd("fix", "mace_nve", "all", "nve"),
                    _cmd("fix", "mace_tstat", "all", "langevin", t, t, damp, w["seed_lammps"])]
        elif frozen == 3:
            out += [_cmd("velocity", *velocity), _cmd("fix", "mace_tstat", "all", "nvt", "temp", t, t, damp)]
        else:                                       # the printed temperature, and fix nvt's own (fix_nh.rst:452-485)
            out += [_cmd("compute_modify", "thermo_temp", "extra/dof", frozen),
                    _cmd("velocity", *(velocity + ["temp", "thermo_temp"])),
                    _cmd("fix", "mace_tstat", "all", "nvt", "temp", t, t, damp),
                    _cmd("compute_modify", "mace_tstat_temp", "extra/dof", frozen)]
        out += _thermo(MD_THERMO) + [
            _cmd("thermo", stride),
            _cmd("dump", "mace_traj", "all", "custom", stride, job + ".lammpstrj", *MD_DUMP_COLUMNS),
            _cmd("dump_modify", "mace_traj", *sort), _cmd("run", md.steps), _cmd("undump", "mace_traj"),
            _cmd("unfix", "mace_tstat")]
        if langevin:
            out.append(_cmd("unfix", "mace_nve"))
    out += _thermo(FINAL_THERMO) + [
        _cmd("run", "0"),
        _cmd("write_dump", "all", "custom", job + "_final.lammpstrj", *DUMP_COLUMNS, "modify", *sort),
        _cmd("write_data", job + "_final.data", "nocoeff")]
    return "\n".join(out) + "\n"


# --- write_input ------------------------------------------------------------------------------------------------

def _resolve(calc, specs, sel, structure):
    """The caller's options map, and every visible spec resolved with the structure known: the caller's user and
    parent values validated again, the values it resolved itself (a drawn seed) kept with their origin."""
    options = dict(_schema._thaw(calc.settings.get("options") or {}))
    keys = {s.key for s in specs}
    user = {k: e["value"] for k, e in options.items()
            if k in keys and isinstance(e, Mapping) and e.get("origin") == "user"}
    parent = {k: e["value"] for k, e in options.items()
              if k in keys and isinstance(e, Mapping) and e.get("origin") in ("parent", "parent-mapped")}
    for k in keys - set(options):
        if calc.settings.get(k) is not None:            # a value without its options entry is the caller's own
            user[k] = calc.settings[k]
    resolved, refusals = _schema.validate_with_origins(specs, user, sel, ctx=OfferContext(structure=structure),
                                                       parent_values=parent or None, draw_seed=True)
    for k, e in options.items():
        if k in resolved and isinstance(e, Mapping) and e.get("value") is not None and e.get("origin") not in _GIVEN:
            resolved[k] = ResolvedDefault(freeze(e["value"]), e["origin"], note=e.get("note") or "")
    return options, resolved, list(refusals)


def _unique(refusals: Sequence[Refusal]) -> List[Refusal]:
    out, seen = [], set()
    for r in refusals:
        if r.reason not in seen:
            seen.add(r.reason)
            out.append(r)
    return out


def _md_intent(calc, val) -> MDIntent:
    """PLX-3: every MD value from the validated settings; only the ensemble from ``calc.md``."""
    thermostat = val("md.thermostat")
    return MDIntent(ensemble=calc.md.ensemble if calc.md is not None else "nvt", thermostat=thermostat,
                    temperature_k=float(val("md.temperature")), timestep_fs=float(val("md.timestep")),
                    steps=int(val("md.steps")), stride=int(val("md.frame_stride")), seed=int(val("md.seed")),
                    friction_per_fs=float(val("md.friction")) if thermostat == "langevin" else None)


def _supercell_of(structure, topo, val) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Any, float]:
    """(n, rule, given, stretch): the supercell ``write_input`` writes, the given ``lammps.supercell`` or else the rule
    (LK12) at the resolved stretch; ``val`` reads the resolved settings."""
    stretch = float(val("lammps.supercell_stretch", SUPERCELL_STRETCH))
    rule = supercell_rule(structure, topo, stretch)
    given = val("lammps.supercell")
    return (tuple(int(x) for x in given) if given is not None else rule), rule, given, stretch


def supercell_atoms(backend, calc, structure) -> int:
    """The atom count of the data file ``write_input`` writes for ``calc`` on ``structure``: the input cell's atoms
    times the copies of its supercell (``_supercell_of``), known before the step runs (the plan's question whether
    the next step runs on the MD supercell). ``backend``: ``codes.get("lammps")``, as ``write_input`` takes it.
    ``RefusedError`` for a structure the force field cannot type."""
    ff = uff_types.forcefield_of(calc.method.name)
    sel = PartialSelection(code=CODE, calc_type=calc.calc_type, extra={"method_class": calc.method.method_class})
    _, resolved, _ = _resolve(calc, _schema.specs_for(sel), sel, structure)

    def val(key, default=None):
        r = resolved.get(key)
        return default if r is None or r.value is None else r.value
    n = _supercell_of(structure, uff_types.topology(structure, ff), val)[0]
    return len(structure.numbers) * n[0] * n[1] * n[2]


#: the endings of the files ``write_input`` writes on the run name, in its order (the input, the data file, the
#: sidecar): ``mace convert`` checks each before writing
WRITTEN = (".lmp", ".data", ".mace.json")


def write_input(backend, calc, work_dir, *, structure=None, parent=None, job_name: Optional[str] = None
                ) -> List[Path]:
    """Write ``<job>.lmp``, ``<job>.data`` and ``<job>.mace.json`` of ``calc`` on ``structure`` into ``work_dir``
    (see the module docstring); every refusal is raised before any file is written."""
    job = job_name or DEFAULT_JOB
    if structure is None:
        raise RefusedError([_refusal(caps.RS8, "structure")])
    verdict = offer(CODE, calc.calc_type, structure, intent_of(calc))
    if isinstance(verdict, Refusal):
        every = backend.model.refusals(structure, calc) if verdict.category == "model" else []
        raise RefusedError(every or [verdict])
    kind = base_kind(calc.calc_type)
    ff = uff_types.forcefield_of(calc.method.name)
    sel = PartialSelection(code=CODE, calc_type=calc.calc_type, extra={"method_class": calc.method.method_class})
    specs = _schema.specs_for(sel)
    stored, resolved, refusals = _resolve(calc, specs, sel, structure)

    def val(key, default=None):
        r = resolved.get(key)
        return default if r is None or r.value is None else r.value

    def origin(key):
        r = resolved.get(key)
        return None if r is None else r.origin

    d = structure.periodicity
    topo = uff_types.topology(structure, ff)
    n, rule, given, stretch = _supercell_of(structure, topo, val)
    if given is not None and not any(r.axis == "lammps.supercell" for r in refusals) and \
            any(p and k < m for p, k, m in zip(structure.pbc, n, rule)):
        refusals.append(_refusal(caps.rs1(n, rule), "lammps.supercell", n))
    md = None
    if kind == "MD":
        seed = val("md.seed")
        if origin("md.seed") == "user" and seed is not None and seed > SEED_SPAN:
            refusals.append(_refusal(caps.RS6, "md.seed", seed))
        if not any((r.axis or "").startswith("md.") for r in refusals):
            md = _md_intent(calc, val)
            rec = backend.capabilities
            refusals.extend(md_gaps(md, code=CODE, label=caps.CODE, thermostats=rec.thermostats,
                                    barostats=rec.barostats, cell_dofs=rec.cell_dofs))
    if refusals:
        raise RefusedError(_unique(refusals))

    # the derived values (LK3: recorded with origin policy) and the written ones
    r_c, width = float(val("lammps.vdw_cutoff")), float(val("lammps.vdw_switch_width"))
    margin = float(val("lammps.box_margin", lschema.derived_box_margin(r_c)))
    derived: Dict[str, Any] = {"lammps.supercell": list(n), "lammps.box_margin": margin,
                               "lammps.supercell_stretch": stretch}
    notes: List[str] = []
    if d == 3 and origin("lammps.box_margin") in _GIVEN:
        notes.append(caps.NOTE_MARGIN_3D)
    if d < 3 and margin > caps.MARGIN_WARN_ABOVE:
        notes.append(caps.W_MARGIN)
    w: Dict[str, Any] = {"forcefield": ff, "r_c": r_c, "r_in": r_c - width}
    if kind == "OPT":
        steps = int(val("min.max_steps"))
        w.update(algorithm=val("min.algorithm"), force_norm=val("min.force_norm"), force_tol=val("min.force_tol"),
                 energy_tol=val("min.energy_tol"), max_steps=steps,
                 maxeval=int(val("lammps.maxeval", lschema.derived_maxeval(steps))),
                 min_dump_every=int(val("lammps.min_dump_every", lschema.derived_min_dump_every(steps))),
                 box_relax=bool(val("lammps.box_relax", False)))
        derived.update({"lammps.maxeval": w["maxeval"], "lammps.min_dump_every": w["min_dump_every"]})
        if w["box_relax"]:
            pressure = float(val("lammps.box_relax_pressure", 0.0)) if d == 3 else 0.0
            derived["lammps.box_relax_pressure"] = pressure
            w.update(pressure_bar=_bar(pressure), tol_bar=_bar(val("lammps.box_relax_pressure_tol", 0.05)))
    seed_lammps = None
    if md is not None:
        seed_lammps = 1 + md.seed % SEED_SPAN
        w.update(md=md, seed_lammps=seed_lammps, velocity=val("md.velocity_init"), friction=float(val("md.friction")))

    # the geometry and the styles
    from ase.data import atomic_masses
    positions = []
    lat = [list(v) if v is not None else [0.0, 0.0, 0.0] for v in structure.lattice]
    for c in _copies(n):
        t = _add(_add(_scale(lat[0], c[0]), _scale(lat[1], c[1])), _scale(lat[2], c[2]))
        positions += [_add(list(p), t) for p in structure.positions]
    fr = build_frame(structure, n, positions, margin)
    m = map_styles(structure, topo)
    terms = supercell_terms(m, n, len(structure.numbers))
    z_of = {t: z for t, z in zip(reversed(topo.types), reversed(structure.numbers))}
    masses = [format(float(atomic_masses[z_of[t]]), ".10g") for t in m.labels]
    elements = [uff_types.symbol(z_of[t]) for t in m.labels]
    data = data_text(job, structure, n, fr, m, terms, masses)
    script = script_text(job, calc, structure, n, m, terms, elements, w)

    # the record (LK4, LK5, L13)
    mine = _schema.provenance_settings(resolved, specs, derived=derived)["options"]
    options = {k: dict(v) for k, v in stored.items()}
    for k, entry in mine.items():
        if k not in options or (options[k].get("value") is None and entry.get("value") is not None):
            options[k] = entry
    if d == 3 and "lammps.box_margin" in options:
        options["lammps.box_margin"]["note"] = caps.NOTE_MARGIN_3D
    styles = [ln for ln in script.splitlines() if ln.split()[:1] and ln.split()[0].endswith(("_style", "special_bonds"))
              and not ln.startswith(("thermo_style", "min_style"))]
    typing = {"atom_types": topo.type_counts(), "terms": topo.counts(), "warnings": list(topo.warnings)}
    multiplicity = n[0] * n[1] * n[2]
    lammps_settings = {"supercell": list(n), "multiplicity": multiplicity, "frame_rotation": fr.rotation,
                       "basis": fr.basis, "flip_c": fr.flip_c, "box": fr.box,
                       "box_margin_A": None if d == 3 else margin, "styles": styles, "typing": typing,
                       "seed_lammps": seed_lammps, "notes": notes}
    lk5 = {"forcefield": ff, "mode": uff_types.MODES[ff], "n_input_atoms": len(structure.numbers),
           "supercell": list(n), "multiplicity": multiplicity, "flip_c": fr.flip_c, "basis": fr.basis,
           "rotation": fr.rotation, "wrap": fr.wrap, "box": fr.box, "box_margin_A": None if d == 3 else margin,
           "type_map": [{"type": t + 1, "uff_type": label, "element": elements[t], "mass": float(masses[t])}
                        for t, label in enumerate(m.labels)],
           "styles": styles, "seed": None if md is None else md.seed, "seed_lammps": seed_lammps,
           "typing": typing, "table_sha256": uff_types.table_sha256(), "notes": notes,
           "rule": {"r_max_A": bonded_extent(structure, topo)[0], "k": bonded_extent(structure, topo)[1],
                    "stretch": stretch, "widths_A": widths(structure), "supercell": list(rule)}}
    flags = {"improper_sign_mismatch": True} if m.improper_sign_mismatch else {}
    material = calc.settings.get("material_id")
    if not isinstance(material, str) or not material.strip():
        material = "structure-" + short_hash(structure_fingerprint(structure), 12)
    from mace.codes import parent_run         # a follow-up records its parent run; a CIF source nothing, as before
    parent_of, parent_calc = parent_run.entry(parent, backend, ".lmp", work_dir)
    record = RunRecord(code=CODE, calc_type=calc.calc_type, material_id=material, method=calc.method, md=md,
                       flags=flags, settings={"options": options, "lammps": lammps_settings},
                       geometry_source_calc_id=parent_calc)
    run = {**record.to_columns(), **record.settings_json_additions(), **({"parent": parent_of} if parent_of else {})}
    # the hashes of the bytes written: an input edited afterwards is caught (runtime._sidecar, work order D6)
    run["inputs"] = [{"file": job + suffix, "role": role, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                     for suffix, role, text in ((".lmp", "main", script), (".data", "data", data))]
    sidecar = canonical_json({"schema": 1, "run": run, "material_id": material, "periodicity": d,
                              "lammps": lk5}) + "\n"

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = [work / (job + suffix) for suffix in WRITTEN]
    for path, text in zip(out, (script, data, sidecar)):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return out


# --- the LAMMPS-child recompute rule (LK37, LC9) ----------------------------------------------------------------

def parent_values(parent_options: Optional[Mapping[str, Any]], supercell_from: Optional[str] = None
                  ) -> Dict[str, Any]:
    """A same-code parent's options as a child's ``parent_values``: the derived values (``DERIVED_KEYS``) only when
    the user set them on the parent (B6 "a"); ``supercell_from="rule"`` (the ``supercell_ask`` answer) drops a
    user-set supercell too, so the child's own rule applies."""
    out: Dict[str, Any] = {}
    for key, entry in (parent_options or {}).items():
        if not isinstance(entry, Mapping) or entry.get("value") is None:
            continue
        if key in DERIVED_KEYS and entry.get("origin") != "user":
            continue
        if key == "lammps.supercell" and supercell_from == "rule":
            continue
        out[key] = entry["value"]
    return out


def supercell_ask(parent_options: Optional[Mapping[str, Any]], child_structure=None,
                  answered: Optional[str] = None) -> Optional[Ask]:
    """LK37's ask when the parent's supercell was user-set (``None`` otherwise, and for a molecule child)."""
    entry = (parent_options or {}).get("lammps.supercell")
    if not isinstance(entry, Mapping) or entry.get("origin") != "user" or entry.get("value") is None:
        return None
    if child_structure is not None and child_structure.periodicity == 0:
        return None
    n = [int(x) for x in entry["value"]]
    return Ask("lammps_supercell", caps.ask_supercell(n), ("rule", "parent"), "rule", answered)
