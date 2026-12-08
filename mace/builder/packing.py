"""The packing kinds' functions (BUILDER §15.7, PB-N3): a box of molecules, guests in the pores of a 3D
framework, and solvent above a 2D slab, placed by Packmol.

The guest is one RDKit conformer (``molecule.from_smiles``: hydrogens, seeded ETKDG, MMFF94, else UFF), reused for
every copy; Packmol rotates and translates the copies. Packmol runs with its periodic boundary (``pbc``, from
Packmol 20.15.0) over the result's periodic axes, so no two molecules come closer than ``tolerance`` across a
cell face either. Packmol 21.2.3's ``pbc`` is orthorhombic and periodic on all three axes (``pbc.f90``,
``delta_vector``): a cell must be rectangular (a refusal names the supercell that makes it so), and for the
slab the period along z is longer than the slab and the solvent plus the tolerance, so no image along z comes
within the tolerance and z stays non-periodic in effect.

Pores (BK111): ``_to_analysis`` converts the source once for ``mace.analysis.porosity``; ``analyze`` gives the
accessible volume (AV = 0 is R-pack-2). The probe-center region C(r_p) = {x : d(x) >= r_p} is split into its
periodic components on porosity's own grid; Packmol keeps every guest atom at least the atom's radius plus the
probe radius from the framework atoms (per-element Packmol radii) and out of the inaccessible pockets (fixed
plug points), and afterwards every guest's center of mass must lie in C(r_p) and in an accessible component.
A placement that fails that check is made again with the next seed of a fixed sequence (``PORE_TRIES``).

Area module (BK4): numpy at module level; RDKit (through ``molecule``), ``mace.analysis.porosity`` and the
Packmol process only inside the kind functions.
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mace.core.refusal import Refusal, RefusedError
from mace.core.structure import Structure

from . import deps
from .base import NOCTX, Built, KindError
from .cell import MAX_BUILD_ATOMS

BUILDER_AREA = True

__all__ = ["R_PACK_1", "R_PACK_2", "R_PACK_3", "R_PACK_RECT", "R_PACK_NARROW", "R_PACK_TIME", "R_PACK_STOPPED",
           "R_PACK_NONE", "R_PACK_NONE_LAYER", "R_PACK_PORES", "R_PACK_WORK", "SIZE_TEXT", "NLOOP", "TIMEOUT_S", "PORE_TRIES", "SEED_STEP", "PLUG_SPACING", "RECT_COS",
           "AVOGADRO", "box", "pore", "solvate_slab", "guest_molecule", "count_from_density", "packing_frame",
           "rectangular_supercell", "pore_grid", "outside_pores", "_to_analysis"]

# BK104: the refusals of BUILDER.md §15.7
R_PACK_1 = "Packmol did not reach the {tolerance} Å tolerance in {loops} loops; lower the count or enlarge the box"
R_PACK_2 = "The pores hold no accessible volume for probe {probe}"
R_PACK_3 = "{n} molecules at {d} g/cm³ do not fit this box"
# provisional (PB-N3): the refusals the contract has no row for. The CLI and MCP print them as they are, so the
# supercell refusals name the tool for every surface: the GUI's menu path and the command (CODES R-1: at most
# 200 characters, so the first clause is short)
SUPERCELL_TOOL = "the Supercell builder (Build › Supercell › Matrix, or mace build run cell.supercell)"
R_PACK_RECT = "Packmol needs a rectangular cell; make the supercell {matrix} first with " + SUPERCELL_TOOL
R_PACK_RECT_NONE = ("Packmol needs a rectangular cell, and no supercell with matrix entries up to ±{limit} is one; "
                    "make one with " + SUPERCELL_TOOL)
R_PACK_NARROW = ("The cell is {width:.1f} Å across, one {guest} needs {need:.1f} Å; make the supercell {matrix} "
                 "first with " + SUPERCELL_TOOL)
R_PACK_NARROW_BOX = "The box is {width:.1f} Å across and one {guest} needs {need:.1f} Å with the tolerance; enlarge it"
R_PACK_TIME = "Packmol did not finish in {seconds:,} s; lower the count or enlarge the box"
R_PACK_STOPPED = "Packmol stopped: {message}"
#: no molecule from a density: what can change the count (the box kind's count field starts at 1)
R_PACK_NONE = "This makes no molecule; raise the density or enlarge the box"
R_PACK_NONE_LAYER = "This makes no molecule; raise the density or the thickness"
#: Packmol converged each time, but every placement left guests outside the accessible pores
R_PACK_PORES = ("Packmol converged, but after {tries} placements guests stayed outside the accessible pores; lower "
                "the count")
#: Packmol's work files go in the build's own folder (``ctx.work_dir``), never $TMPDIR
R_PACK_WORK = "Packmol cannot write its work files in {folder}: {error}"
SIZE_TEXT = "This makes {n:,} atoms; builds stop at {max:,}"       # the Builder's size refusal (nano.SIZE_TEXT)

#: design constants (decision 58 does not apply: none is a user default; each is stated in the hand-off)
NLOOP = 400                 # Packmol's nloop: 21.2.3 chose 400 GENCAN loops by itself for one free type
TIMEOUT_S = 1800            # s: one Packmol run
PORE_TRIES = 5              # placements tried before R_PACK_PORES when guests land outside the accessible pores
SEED_STEP = 1000003         # the next Packmol seed of a retry: seed + k * SEED_STEP (mod the seed range)
PLUG_SPACING = 1.0          # Å: the spacing of the fixed points that fill the inaccessible pockets
RECT_COS = 1e-6             # |cos| between two cell vectors below which they count as perpendicular
RECT_LIMIT = 3              # the supercell search for a rectangular cell: coefficients within ±3
EDGE_MARGIN = 0.25          # Å: Packmol keeps "inside box" only to its precision (0.07 Å over seen on h-BN), so
#                             the regions are inset by this much (the box's faces, the solvent layer's floor)
AVOGADRO = 6.02214076e23    # 1/mol, the SI value (exact since 2019)

_TITLES = {"box": "Box of molecules", "pore": "Guests in pores", "solvate_slab": "Solvated slab"}
_SEED_RANGE = 2 ** 31 - 2
_BANNER = re.compile(r"Version\s+(\d+(?:\.\d+)+)")


def _refuse(text: str, axis: str = "", category: str = "input", value: Any = None) -> RefusedError:
    return RefusedError([Refusal(text, axis=axis, value=value, category=category)])


def _fmt(x: float) -> str:
    return f"{float(x):g}"


# --- the guest ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Guest:
    structure: Structure            # the conformer, centered at its center of mass
    formula: str
    molar_mass: float               # g/mol, RDKit's MolWt of the SMILES
    vdw_volume: float               # Å³, RDKit's ComputeMolVolume of the conformer
    diameter: float                 # Å, the largest distance between two of its atoms
    note: str                       # the embedding's force field, from its summary


def guest_molecule(smiles: str, seed: Optional[int], *, key: str, ctx: Any = NOCTX) -> Guest:
    """One RDKit conformer of ``smiles`` (``molecule.from_smiles`` with hydrogens and MMFF94, UFF when MMFF has
    no parameters), its molar mass and its van der Waals volume. RDKit's refusals keep their text and name
    ``key``."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from . import molecule
    values = {"smiles.text": smiles, "smiles.hydrogens": True, "smiles.forcefield": "mmff", "smiles.clean": False}
    try:
        try:
            built = molecule.from_smiles(None, values, ctx=ctx, seed=seed)
        except RefusedError as exc:
            if not any(r.reason == molecule.R_MOL_3 for r in exc.refusals):
                raise
            built = molecule.from_smiles(None, {**values, "smiles.forcefield": "uff"}, ctx=ctx, seed=seed)
    except RefusedError as exc:
        raise RefusedError([dataclasses.replace(r, axis=r.axis or key) for r in exc.refusals]) from None
    st = built.structure
    mol = Chem.MolFromSmiles(smiles)
    mass = float(Descriptors.MolWt(mol))
    pos = np.asarray(st.positions, float)
    w = np.array([_mass(z) for z in st.numbers])
    com = (w[:, None] * pos).sum(axis=0) / w.sum()
    pos = pos - com
    skeleton = molecule._skeleton(st.numbers, pos.tolist(), [])
    volume = float(AllChem.ComputeMolVolume(skeleton))
    diam = float(max((np.linalg.norm(p - q) for p in pos for q in pos), default=0.0))
    centered = dataclasses.replace(st, positions=tuple(tuple(float(x) for x in p) for p in pos))
    formula = built.summary.split(",", 1)[0]
    note = "; ".join(p for p in built.summary.split("; ")[1:] if not p.startswith("ETKDG"))
    return Guest(centered, formula, mass, volume, diam, note)


def count_from_density(density: float, volume_a3: float, molar_mass: float) -> int:
    """N = round(ρ V N_A / M): ρ in g/cm³, V in Å³ (1 Å³ = 1e-24 cm³), M in g/mol."""
    return int(round(float(density) * float(volume_a3) * 1e-24 * AVOGADRO / float(molar_mass)))


def _fits(n: int, guest: Guest, volume_a3: float, density: Optional[float], key: str) -> None:
    """R-pack-3 when n copies at the guest's van der Waals volume exceed the region."""
    if n * guest.vdw_volume > volume_a3:
        d = density if density is not None else n * guest.molar_mass / AVOGADRO / (volume_a3 * 1e-24)
        raise _refuse(R_PACK_3.format(n=f"{n:,}", d=f"{d:.3g}"), axis=key, value=n)


def _size(n_atoms: int) -> None:
    if n_atoms > MAX_BUILD_ATOMS:
        raise _refuse(SIZE_TEXT.format(n=n_atoms, max=MAX_BUILD_ATOMS), category="build")


# --- the packing frame ---------------------------------------------------------------------------------------

def _perpendicular(vectors: Sequence[np.ndarray]) -> bool:
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            u, v = vectors[i], vectors[j]
            if abs(float(u @ v)) > RECT_COS * float(np.linalg.norm(u) * np.linalg.norm(v)):
                return False
    return True


def packing_frame(vectors: Sequence[Sequence[float]]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For perpendicular cell vectors (two in xy for a slab, or three): ``(Q, lo, hi)`` with Q a proper rotation
    (det +1) that turns each vector onto its own axis (a, b, c onto ±x, ±y, ±z) and Packmol's box [lo, hi] in that
    frame; None when the vectors are not perpendicular."""
    vecs = [np.asarray(v, float) for v in vectors]
    if not _perpendicular(vecs):
        return None
    a = vecs[0] / np.linalg.norm(vecs[0])
    if len(vecs) == 2:
        z = np.array([0.0, 0.0, 1.0])
        b = np.cross(z, a)
        q = np.array([a, b, z])
    else:
        b = vecs[1] / np.linalg.norm(vecs[1])
        q = np.array([a, b, np.cross(a, b)])
    lo, hi = np.zeros(3), np.zeros(3)
    for i, v in enumerate(vecs):
        w = q @ v
        lo[i], hi[i] = min(0.0, w[i]), max(0.0, w[i])
    return q, lo, hi


def rectangular_supercell(vectors: Sequence[Sequence[float]], need: float = 0.0) -> Optional[List[List[int]]]:
    """The supercell matrix (rows of M times the cell, positive determinant) of the smallest rectangular
    supercell with coefficients within ±RECT_LIMIT, each new vector repeated until it is at least ``need`` Å
    long; None when there is none. Two vectors (a slab) give a 3 × 3 matrix with 1 along c."""
    vecs = np.asarray(vectors, float)
    dim = len(vecs)
    rng = range(-RECT_LIMIT, RECT_LIMIT + 1)
    coeffs = np.array([c for c in np.ndindex(*(len(rng),) * dim)]) - RECT_LIMIT
    coeffs = coeffs[np.any(coeffs != 0, axis=1)]
    cart = coeffs @ vecs
    norm = np.linalg.norm(cart, axis=1)
    unit = cart / norm[:, None]
    best = None
    cos = np.abs(unit @ unit.T)
    eye = np.eye(dim, dtype=int)

    def rank(rows):
        # the fewest cells, then the shortest vectors, then the most of the cell's own axes kept
        m = np.array(rows, float)
        kept = int(sum(np.array_equal(r, e) for r, e in zip(np.array(rows), eye)))
        return (int(round(np.linalg.det(m))), round(float(np.linalg.norm(m @ vecs, axis=1).sum()), 6), -kept,
                int(np.abs(np.array(rows) - eye).sum()))

    if dim == 2:
        for i, j in zip(*np.nonzero(cos <= RECT_COS)):
            key = rank([coeffs[i], coeffs[j]])
            if key[0] > 0 and (best is None or key < best[0]):
                best = (key, [coeffs[i], coeffs[j]])
    else:
        pairs = [(i, j) for i, j in zip(*np.nonzero(cos <= RECT_COS)) if i != j]
        for i, j in pairs:
            normal = np.cross(unit[i], unit[j])
            for k in np.nonzero(np.abs(np.abs(unit @ normal) - 1.0) <= RECT_COS)[0]:
                key = rank([coeffs[i], coeffs[j], coeffs[k]])
                if key[0] > 0 and (best is None or key < best[0]):
                    best = (key, [coeffs[i], coeffs[j], coeffs[k]])
    if best is None:
        return None
    rows = []
    for c in best[1]:
        length = float(np.linalg.norm(np.asarray(c, float) @ vecs))
        n = max(1, int(math.ceil(need / length - 1e-9))) if need > 0 else 1
        rows.append([int(n * x) for x in c])
    if dim == 2:
        rows = [r + [0] for r in rows] + [[0, 0, 1]]
    return rows


def _matrix_text(m: Sequence[Sequence[int]]) -> str:
    return "[" + ", ".join("[" + ", ".join(str(int(x)) for x in row) + "]" for row in m) + "]"


def _frame_or_refuse(vectors: Sequence[Sequence[float]], guest: Optional[Guest], tolerance: float, key: str,
                     *, box: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The packing frame of a source cell, or the refusal that names the supercell to make first: a cell that is
    not rectangular, or narrower than one guest plus the tolerance (a molecule would touch its own image)."""
    need = (guest.diameter if guest is not None else 0.0) + float(tolerance)
    frame = packing_frame(vectors)
    widths = [float(np.linalg.norm(v)) for v in vectors]
    if frame is not None and min(widths) >= need:
        return frame
    if box:
        raise _refuse(R_PACK_NARROW_BOX.format(width=min(widths), guest=guest.formula, need=need), axis=key)
    m = rectangular_supercell(vectors, need)
    if m is None:
        raise _refuse(R_PACK_RECT_NONE.format(limit=RECT_LIMIT), axis="source", category="structure")
    if frame is None:
        raise _refuse(R_PACK_RECT.format(matrix=_matrix_text(m)), axis="source", category="structure")
    raise _refuse(R_PACK_NARROW.format(width=min(widths), guest=guest.formula, need=need, matrix=_matrix_text(m)),
                  axis="source", category="structure")


def _wrap_into(q: np.ndarray, lo: np.ndarray, hi: np.ndarray, cell: np.ndarray, pos: np.ndarray,
               periodic: Sequence[bool]) -> np.ndarray:
    """Positions in the packing frame, wrapped into [lo, hi) along the periodic axes (Packmol: a fixed molecule
    must lie inside the periodic box)."""
    p = pos @ q.T
    w = cell @ q.T                    # each row along its own axis
    for i in range(3):
        if periodic[i]:
            length = w[i, i]
            p[:, i] = lo[i] + np.mod(p[:, i] - lo[i], abs(length))
    return p


# --- Packmol ---------------------------------------------------------------------------------------------------

def _packmol(title: str) -> str:
    exe = shutil.which("packmol")
    if exe is None:
        deps.reset()
        raise RefusedError([deps.refusal("packmol", title)])
    return exe


def _xyz(path: Path, symbols: Sequence[str], pos: np.ndarray, comment: str = "mace") -> None:
    lines = [str(len(symbols)), comment] + [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(symbols, pos)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_xyz(path: Path) -> np.ndarray:
    rows = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n = int(rows[0].split()[0])
    return np.array([[float(v) for v in r.split()[1:4]] for r in rows[2:2 + n]], float)


def packmol_seed(seed: Optional[int], k: int = 0) -> int:
    """Packmol's seed for try ``k`` of a build seeded ``seed``: 1 + (seed + k * SEED_STEP) mod (2³¹ - 2), so it is
    never 0 or -1 (Packmol's "seed -1" draws one from the clock)."""
    return 1 + (int(seed or 0) + k * SEED_STEP) % _SEED_RANGE


def _run_packmol(exe: str, folder: Path, ctx: Any) -> Tuple[int, str]:
    """Run ``packmol < pack.inp`` in ``folder`` with the timeout; ``(exit status, output)``. A canceled task stops
    the process."""
    log = folder / "pack.log"
    with open(folder / "pack.inp", "rb") as stdin, open(log, "wb") as out:
        proc = subprocess.Popen([exe], stdin=stdin, stdout=out, stderr=subprocess.STDOUT, cwd=str(folder))
        start = time.monotonic()
        try:
            while True:
                try:
                    rc = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    ctx.check()
                    if time.monotonic() - start > TIMEOUT_S:
                        proc.kill()
                        proc.wait()
                        raise _refuse(R_PACK_TIME.format(seconds=TIMEOUT_S), category="build") from None
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise
    return rc, log.read_text(encoding="utf-8", errors="replace")


def _version(text: str) -> str:
    m = _BANNER.search(text)
    return m.group(1) if m else "unknown"


def _pack(title: str, structures: Sequence[Mapping[str, Any]], guest: Guest, n: int, tolerance: float,
          lo: np.ndarray, hi: np.ndarray, seed: int, ctx: Any, region: Optional[Tuple[np.ndarray, np.ndarray]] = None
          ) -> Tuple[np.ndarray, str]:
    """One Packmol run: the fixed ``structures`` (``{"symbols", "pos", "radius"}``), then ``n`` copies of the guest
    inside ``region`` (else Packmol's periodic box), with ``pbc lo hi``; the guests' positions in the packing frame
    (``n * atoms`` rows, molecule by molecule) and Packmol's version."""
    exe = _packmol(title)
    # the work files go in the build's folder (a GUI job's, the CLI's current folder, MCP's served folder; the
    # current folder for a ctx without one) and are removed after the run: never $TMPDIR or /tmp
    work = str(getattr(ctx, "work_dir", None) or os.getcwd())
    try:
        scratch = tempfile.TemporaryDirectory(prefix=".mace-pack-", dir=work)
    except OSError as exc:
        raise _refuse(R_PACK_WORK.format(folder=work, error=exc.strerror or exc), category="build") from None
    with scratch as tmp:
        folder = Path(tmp)
        lines = [f"tolerance {_fmt(tolerance)}", "filetype xyz", "output packed.xyz", f"seed {int(seed)}",
                 f"nloop {NLOOP}", "pbc " + " ".join(f"{x:.6f}" for x in list(lo) + list(hi))]
        n_fixed = 0
        for k, s in enumerate(structures):
            name = f"fixed{k}.xyz"
            _xyz(folder / name, s["symbols"], s["pos"])
            n_fixed += len(s["symbols"])
            lines += [f"structure {name}", "  number 1", "  fixed 0. 0. 0. 0. 0. 0."]
            if s.get("radius") is not None:
                lines.append(f"  radius {s['radius']:.6f}")
            lines.append("end structure")
        gst = guest.structure
        _xyz(folder / "guest.xyz", _symbols(gst.numbers), np.asarray(gst.positions, float))
        lines += ["structure guest.xyz", f"  number {int(n)}"]
        if region is not None:
            lines.append("  inside box " + " ".join(f"{x:.6f}" for x in list(region[0]) + list(region[1])))
        lines.append("end structure")
        (folder / "pack.inp").write_text("\n".join(lines) + "\n", encoding="utf-8")
        ctx.progress(0.3, "Packmol")
        rc, text = _run_packmol(exe, folder, ctx)
        version = _version(text)
        if rc == 173 or (rc == 0 and "Success!" not in text):
            raise _refuse(R_PACK_1.format(tolerance=_fmt(tolerance), loops=NLOOP), category="build")
        if rc != 0:
            msg = next((ln.strip() for ln in text.splitlines() if "ERROR" in ln), f"exit status {rc}")
            raise _refuse(R_PACK_STOPPED.format(message=msg.rstrip(" .")[:150]), category="build")
        pos = _read_xyz(folder / "packed.xyz")
    return pos[n_fixed:], version


# --- assembling the result ---------------------------------------------------------------------------------------

def _assemble(source: Optional[Structure], guest: Guest, n: int, guest_pos: np.ndarray,
              lattice: Sequence[Optional[Sequence[float]]], pbc: Tuple[bool, bool, bool]) -> Structure:
    g = guest.structure
    k = g.n_sites
    numbers = list(source.numbers if source is not None else ()) + list(g.numbers) * n
    positions = [list(p) for p in (source.positions if source is not None else ())] + guest_pos.tolist()
    offset = source.n_sites if source is not None else 0
    bonds = list(source.bonds if source is not None else ())
    for m in range(n):
        bonds += [(offset + m * k + i, offset + m * k + j, float(o)) for i, j, o in g.bonds]
    labels: Tuple[str, ...] = ()
    if (source is not None and source.labels) or g.labels:
        src = list(source.labels or _symbols(source.numbers)) if source is not None else []
        labels = tuple(src + list(g.labels or _symbols(g.numbers)) * n)
    charge = (source.charge if source is not None else 0) + n * g.charge
    unpaired = None
    if g.n_unpaired is not None and (source is None or source.n_unpaired is not None):
        unpaired = (source.n_unpaired if source is not None else 0) + n * g.n_unpaired
    return Structure.from_cell(numbers, positions, lattice, pbc=pbc, labels=labels, charge=charge,
                               n_unpaired=unpaired, bonds=tuple(bonds))


def _summary(n: int, guest: Guest, where: str, tolerance: float, version: str, seed: Optional[int],
             extra: str = "") -> str:
    # "Packmol <version> seed <n>" reads "Packmol <version>" where the dialog hides the seed (its readout drops a
    # clause's trailing " seed <n>", as for the molecule kinds' "ETKDG v3 seed <n>")
    parts = [f"{n:,} × {guest.formula} {where}", f"tolerance {_fmt(tolerance)} Å", f"Packmol {version} seed {seed}"]
    if extra:
        parts.append(extra)
    if guest.note:
        parts.append("guest: " + guest.note)
    return "; ".join(parts)


# --- pack.box ----------------------------------------------------------------------------------------------------

def box(source: Optional[Structure], values: Mapping[str, Any], *, ctx: Any = NOCTX,
        seed: Optional[int] = None) -> Built:
    """``pack.box``: copies of one molecule in an orthorhombic periodic box, by count or by density."""
    title = _TITLES["box"]
    size = np.asarray(values.get("box.size", (20.0, 20.0, 20.0)), float)
    tol = float(values.get("box.tolerance", 2.0))
    by = values.get("box.amount_by", "count")
    with deps.require("rdkit", title):
        guest = guest_molecule(str(values["box.guest"]), seed, key="box.guest", ctx=ctx)
    volume = float(np.prod(size))
    density = float(values.get("box.density", 1.0)) if by == "density" else None
    n = count_from_density(density, volume, guest.molar_mass) if by == "density" else int(values.get("box.count", 10))
    key = "box.density" if by == "density" else "box.count"
    if n < 1:
        raise _refuse(R_PACK_NONE, axis=key)
    _fits(n, guest, volume, density, key)
    _size(n * guest.structure.n_sites)
    cell = np.diag(size)
    q, lo, hi = _frame_or_refuse(list(cell), guest, tol, "box.size", box=True)
    m = EDGE_MARGIN
    pseed = packmol_seed(seed)
    pos, version = _pack(title, (), guest, n, tol, lo, hi, pseed, ctx, region=(lo + m, hi - m))
    structure = _assemble(None, guest, n, pos @ q, [list(r) for r in cell], (True, True, True))
    where = "in a " + " × ".join(_fmt(x) for x in size) + " Å box"
    if density is not None:
        where += f" ({_fmt(density)} g/cm³)"
    return Built(structure=structure, summary=_summary(n, guest, where, tol, version, seed))


# --- pack.solvate_slab ---------------------------------------------------------------------------------------------

def solvate_slab(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX,
                 seed: Optional[int] = None) -> Built:
    """``pack.solvate_slab``: a solvent layer of ``thickness`` above the slab's top atoms, at the tolerance from
    them, by density; the result is the slab plus the solvent, 2D in xy with +z normal and no vacuum."""
    title = _TITLES["solvate_slab"]
    if source.pbc != (True, True, False):
        raise KindError(f"BK19: pack.solvate_slab: the source's pbc {source.pbc} is not a slab's (True, True, False)")
    a, b = (np.asarray(v, float) for v in source.lattice[:2])
    if abs(a[2]) > 1e-9 or abs(b[2]) > 1e-9:
        raise KindError("BK19: pack.solvate_slab: the slab's cell vectors are not in the xy plane")
    tol = float(values.get("solvate.tolerance", 2.0))
    thick = float(values.get("solvate.thickness", 10.0))
    density = float(values.get("solvate.density", 1.0))
    with deps.require("rdkit", title):
        guest = guest_molecule(str(values.get("solvate.guest") or "O"), seed, key="solvate.guest", ctx=ctx)
    q, lo, hi = _frame_or_refuse([a, b], guest, tol, "source")
    area = float(np.linalg.norm(np.cross(a, b)))
    n = count_from_density(density, area * thick, guest.molar_mass)
    if n < 1:
        raise _refuse(R_PACK_NONE_LAYER, axis="solvate.density")
    _fits(n, guest, area * thick, density, "solvate.density")
    _size(source.n_sites + n * guest.structure.n_sites)
    src = np.asarray(source.positions, float)
    cell = np.array([a, b, [0.0, 0.0, 1.0]])
    fixed = _wrap_into(q, lo, hi, cell, src, (True, True, False))
    zmin, ztop = float(fixed[:, 2].min()), float(fixed[:, 2].max())
    z0 = ztop + tol + EDGE_MARGIN
    lo3 = np.array([lo[0], lo[1], zmin - EDGE_MARGIN])
    hi3 = np.array([hi[0], hi[1], z0 + thick + tol + 1.0])     # z longer than everything + the tolerance
    region = (np.array([lo[0], lo[1], z0]), np.array([hi[0], hi[1], z0 + thick]))
    pseed = packmol_seed(seed)
    pos, version = _pack(title, ({"symbols": _symbols(source.numbers), "pos": fixed},), guest, n, tol, lo3, hi3,
                         pseed, ctx, region=region)
    if float(pos[:, 2].max()) - zmin + tol > hi3[2] - lo3[2] or float(pos[:, 2].min()) < ztop + tol:
        # an image along z within the tolerance, or a solvent atom below the layer's floor: not this placement
        raise _refuse(R_PACK_1.format(tolerance=_fmt(tol), loops=NLOOP), category="build")
    structure = _assemble(source, guest, n, pos @ q, [list(a), list(b), None], (True, True, False))
    where = f"in a {_fmt(thick)} Å layer above the slab ({_fmt(density)} g/cm³)"
    return Built(structure=structure, summary=_summary(n, guest, where, tol, version, seed))


# --- pack.pore -------------------------------------------------------------------------------------------------------

def _to_analysis(structure: Structure):
    """BK111: ``structure`` as ``mace.analysis.structure.Structure`` (cell rows, fractional coordinates, numbers,
    pbc). A non-periodic axis gets a 0.5 Å stand-in vector, which ``porosity.open_box`` replaces by a box around
    the atoms (as for a CRYSTAL slab's dummy vector)."""
    from mace.analysis.structure import Structure as AnalysisStructure
    rows = []
    for i, v in enumerate(structure.lattice):
        if v is not None:
            rows.append([float(x) for x in v])
        else:
            e = [0.0, 0.0, 0.0]
            e[i] = 0.5
            rows.append(e)
    cell = np.array(rows, float)
    if abs(np.linalg.det(cell)) < 1e-12:
        raise KindError("BK111: the structure's cell is singular")
    frac = np.asarray(structure.positions, float).reshape(-1, 3) @ np.linalg.inv(cell)
    return AnalysisStructure(cell, frac, np.asarray(structure.numbers, int), structure.pbc)


@dataclasses.dataclass
class PoreGrid:
    """The probe-center region C(r_p) of a 3D framework on porosity's grid, split into periodic components."""
    st: Any                         # the analysis structure, wrapped
    radii: np.ndarray               # the atoms' radii (porosity.atom_radii, CCDC)
    probe: str
    r_p: float
    field: Any                      # porosity.SurfaceDistance: d(x)
    shape: Tuple[int, int, int]
    label: np.ndarray               # each voxel's component root (0: outside C(r_p))
    accessible: np.ndarray          # bool grid: in an accessible component

    def pockets(self) -> np.ndarray:
        return (self.label > 0) & ~self.accessible


def pore_grid(ast: Any, probe: str, ctx: Any = NOCTX) -> PoreGrid:
    """C(r_p) on the grid ``porosity.analyze`` uses (its spacing and point limit), with ``porosity.Components``'
    periodic components; a component that reaches its own periodic image is accessible (``accessible_roots``)."""
    from mace.analysis import porosity
    r_p, name = porosity.probe_radius(probe)
    st = ast.wrapped()
    radii = porosity.atom_radii(st)
    shape, _ = porosity._grid_shape(st, porosity.DEFAULT_SPACING, porosity.DEFAULT_MAX_POINTS)
    field = porosity.SurfaceDistance(st, radii)
    cart = porosity._grid_frac(shape) @ st.cell
    d = np.empty(len(cart))
    chunk = 400_000
    for k in range(0, len(cart), chunk):
        ctx.check()
        d[k:k + chunk] = field(cart[k:k + chunk], frac_in_cell=True)
    comps = porosity.Components(d.reshape(shape) >= r_p, st.pbc)
    roots = comps.accessible_roots()
    acc = np.isin(comps.label, roots) if roots else np.zeros(shape, bool)
    return PoreGrid(st, radii, name, r_p, field, tuple(shape), comps.label, acc)


def outside_pores(grid: PoreGrid, points: np.ndarray) -> np.ndarray:
    """For each Cartesian point: True when d(x) < r_p, or when none of the 8 grid points around it belongs to an
    accessible component."""
    pts = np.atleast_2d(np.asarray(points, float))
    d = grid.field(pts)
    frac = grid.field.wrap_frac(pts @ grid.field.inv)
    shape = np.array(grid.shape)
    base = np.floor(frac * shape).astype(int)
    hit = np.zeros(len(pts), bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ijk = (base + np.array([dx, dy, dz])) % shape
                hit |= grid.accessible[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    return (d < grid.r_p - 1e-9) | ~hit


def _plugs(grid: PoreGrid) -> Tuple[np.ndarray, float]:
    """Fixed points that fill the inaccessible pockets: the centers of the blocks of k × k × k voxels (k·h about
    PLUG_SPACING) that hold a pocket voxel, and the radius that covers a block."""
    pockets = grid.pockets()
    if not pockets.any():
        return np.zeros((0, 3)), 0.0
    shape = np.array(grid.shape)
    h = np.linalg.norm(grid.st.cell, axis=1) / shape
    k = max(1, int(round(PLUG_SPACING / float(h.min()))))
    ijk = np.argwhere(pockets) // k
    blocks = np.unique(ijk, axis=0)
    frac = (blocks * k + (k - 1) / 2.0) / shape
    radius = 0.5 * float(np.linalg.norm(k * h))
    return frac @ grid.st.cell, radius


def pore(source: Structure, values: Mapping[str, Any], *, ctx: Any = NOCTX, seed: Optional[int] = None) -> Built:
    """``pack.pore``: guests in the accessible pores of a 3D framework for ``pore.probe``; the framework is fixed,
    the result keeps the source's cell."""
    title = _TITLES["pore"]
    if source.periodicity != 3:
        raise KindError(f"BK19: pack.pore: the source is {source.periodicity}D, not 3D")
    from mace.analysis import porosity
    probe = str(values.get("pore.probe", porosity.DEFAULT_PROBE))
    tol = float(values.get("pore.tolerance", 2.0))
    n = int(values.get("pore.count", 10)) * 1          # per_cell: one cell (a supercell is an earlier step)
    cell = np.array([list(v) for v in source.lattice], float)
    with deps.require("rdkit", title):
        guest = guest_molecule(str(values["pore.guest"]), seed, key="pore.guest", ctx=ctx)
    ast = _to_analysis(source)
    ctx.progress(0.02, "pores")
    res = porosity.analyze(ast, probe=probe, surface_samples=20, check=ctx.check)
    av = float(res["AV"]["A3"])
    if av <= 0.0:
        raise _refuse(R_PACK_2.format(probe=probe), axis="pore.probe", value=probe, category="structure")
    grid = pore_grid(ast, probe, ctx)
    if not grid.accessible.any():
        raise _refuse(R_PACK_2.format(probe=probe), axis="pore.probe", value=probe, category="structure")
    q, lo, hi = _frame_or_refuse(list(cell), guest, tol, "source")
    _size(source.n_sites + n * guest.structure.n_sites)
    src = np.asarray(source.positions, float)
    fixed = _wrap_into(q, lo, hi, cell, src, (True, True, True))
    symbols = _symbols(source.numbers)
    structures: List[Dict[str, Any]] = []
    for el in sorted(set(symbols)):
        idx = [i for i, s in enumerate(symbols) if s == el]
        r_el = float(grid.radii[idx[0]])          # pore_grid keeps the source's atom order
        structures.append({"symbols": [el] * len(idx), "pos": fixed[idx],
                           "radius": max(tol / 2.0, r_el + grid.r_p - tol / 2.0)})
    plugs, plug_r = _plugs(grid)
    if len(plugs):
        p = _wrap_into(q, lo, hi, cell, plugs, (True, True, True))
        structures.append({"symbols": ["X"] * len(p), "pos": p, "radius": plug_r})
    k_atoms = guest.structure.n_sites
    w = np.array([_mass(z) for z in guest.structure.numbers])
    for k in range(PORE_TRIES):
        pseed = packmol_seed(seed, k)
        pos, version = _pack(title, structures, guest, n, tol, lo, hi, pseed, ctx)
        cart = pos @ q
        coms = np.array([(w[:, None] * cart[m * k_atoms:(m + 1) * k_atoms]).sum(axis=0) / w.sum()
                         for m in range(n)])
        bad = outside_pores(grid, coms)
        if not bad.any():
            break
        ctx.progress(0.3, f"{int(bad.sum())} outside the pores; another placement")
    else:
        raise _refuse(R_PACK_PORES.format(tries=PORE_TRIES), axis="pore.count", category="build")
    structure = _assemble(source, guest, n, cart, [list(r) for r in cell], (True, True, True))
    where = f"in the pores for probe {probe} (accessible volume {av:,.0f} Å³)"
    extra = f"placement {k + 1} of {PORE_TRIES}" if k else ""
    return Built(structure=structure, summary=_summary(n, guest, where, tol, version, seed, extra))


def _mass(z: int) -> float:
    from rdkit import Chem
    return float(Chem.GetPeriodicTable().GetAtomicWeight(int(z)))


def _symbols(numbers: Sequence[int]) -> List[str]:
    from rdkit import Chem
    table = Chem.GetPeriodicTable()
    return [table.GetElementSymbol(int(z)) for z in numbers]
