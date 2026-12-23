"""PL-B: the LAMMPS writer (``mace/codes/lammps/write.py``; LAMMPS.md L1, L4-L8, LK37; PL-B brief §2).

Parts: 1 the golden inputs; 2 the supercell rule; 3 the frame (round trip, tilts, snap rule); 4 the style mapping
(coefficients against ``uff.Terms``); 5 the input script (LK22 order, OPT norm and box-relaxation check, MD, seed);
6 refusals before any file (B3); 7 the MD values from ``settings`` (PLX-3); 8 the LAMMPS-child recompute rule
(LK37, LC9); 9 the registration (a fresh child process, ``for_input``, ``claims_output``).

V2 sources: the supercell numbers are LK15's hand calculation (diamond ``bulk("C", "diamond", a=3.5668)``,
PLX-27; hBN) or the L6 formula evaluated here on the typer's own ``Topology`` (polyacetylene, SOD), never
``write.py``'s rule; kappa is ``mace.constants.CALORIE_J * mace.core.units.KJ_MOL_TO_EV`` (LK18); every
coefficient is ``uff.Terms`` (the live UFF of ``mace calc``) times kappa and its LK19 row factor; the strings are
``capabilities``' LK38 texts; the seed mapping and the LK22 line lists are hand-written from the contract.

Every case that types a structure needs ASE (``uff_typing``, ``ase.data.atomic_masses``; LK8, LK19): without it
(CI's main job) those cases skip and CI's optional-deps job runs them.
"""
import gzip
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter

import pytest

from helpers import REPO_ROOT, minimal_env
from mace import codes
from mace.codes import schema
from mace.codes.lammps import capabilities as caps
from mace.codes.lammps import write as lw
from mace.constants import CALORIE_J
from mace.core.calculation import CalculationSpec
from mace.core.dynamics import MDIntent
from mace.core.handoff import Ask
from mace.core.refusal import RefusedError
from mace.core.selection import PartialSelection
from mace.core.structure import Structure
from mace.core.units import KJ_MOL_TO_EV
from mace.methods import descriptor

ENTRY = codes.entry("lammps")  # the registry's own entry, every field (REV-W20b 10)
SUITE = REPO_ROOT / "examples" / "suite"
GOLDEN = REPO_ROOT / "tests" / "data" / "lammps" / "golden_inputs"
REGEN = os.environ.get("MACE_REGEN_LAMMPS_GOLDEN") == "1"
#: LK18: kcal/mol in eV from MACE's own constants (not from write.py)
KAPPA = CALORIE_J * KJ_MOL_TO_EV
#: LK19 writes every number with format(x, ".15g"): the written text is within half a unit of the 15th significant
#: digit, 5e-15 relative (the brief's 1e-15 bound does not survive that rounding)
PRINTED = 6e-15
#: LK10: round trip of the written coordinates
ROUND_TRIP_A = 1e-10
#: golden comparison: numeric tokens equal within 1e-12 relative (absolute at zero), a property of the
#: numpy/BLAS builds of the interpreters CI runs (no independent source; brief §2.1)
TOKEN_TOL = 1e-12
#: a golden above this size is stored gzip-compressed: the brief's 64 KiB left 444 KiB on disk, over the 400 KiB
#: budget (three uncompressed 54 KiB SOD data files); 32 KiB gives about 315 KiB
GZIP_ABOVE = 32 * 1024
FF = {"method_class": "forcefield"}
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _ase():
    return pytest.importorskip("ase", reason="the LAMMPS writer types structures with ASE (LK8, LK19)")


@pytest.fixture
def lammps():
    """The registered backend (PL-B registers ``lammps``; before that commit the test registers it)."""
    added = False
    try:
        codes.entry("lammps")
    except codes.UnknownCode:
        codes.register(ENTRY)
        added = True
    try:
        yield codes.get("lammps")
    finally:
        if added:
            codes._unregister("lammps")


@pytest.fixture
def seed777(monkeypatch):
    import secrets
    monkeypatch.setattr(secrets, "randbelow", lambda n: 777)


# --- structures --------------------------------------------------------------------------------------------------

def _suite(rel, dim):
    """A suite CIF as ``Structure`` (MACE's CIF reader, ``mace.utils.cif_symbols.read_cif``; the folder's
    periodic axes)."""
    _ase()
    from mace.utils.cif_symbols import read_cif
    return Structure.from_ase(read_cif(SUITE / rel), pbc=tuple(i < dim for i in range(3)))


def ec():
    return _suite("5-molecule-0d/EC/OPT/EC_opt.cif", 0)


def diamond():
    """LK15 and PLX-27: the FCC primitive cell at a = 3.5668 Å. The suite's ``diamond_opt.cif`` (one site at
    1/8 1/8 1/8, F d -3 m) reads as 16 atoms 1.2533 Å apart under ASE's origin choice 1, not diamond."""
    _ase()
    from ase.build import bulk
    return Structure.from_ase(bulk("C", "diamond", a=3.5668), pbc=(True, True, True))


def hbn():
    return _suite("3-slab-2d/hBN/structure/hBN.cif", 2)


def polyacetylene():
    return _suite("4-polymer-1d/polyacetylene/structure/polyacetylene.cif", 1)


def sod():
    return _suite("1-porous/SOD/structure/SOD.cif", 3)


def ec_in_box():
    """EC centered in a 16 Å cubic cell with pbc on all axes (the decision-58 fixture, PLX-1)."""
    s = ec()
    lo = [min(p[k] for p in s.positions) for k in range(3)]
    hi = [max(p[k] for p in s.positions) for k in range(3)]
    shift = [8.0 - (lo[k] + hi[k]) / 2 for k in range(3)]
    pos = [[p[k] + shift[k] for k in range(3)] for p in s.positions]
    return Structure.from_cell(list(s.numbers), pos, [[16.0, 0, 0], [0, 16.0, 0], [0, 0, 16.0]],
                               pbc=(True, True, True))


def argon(cell):
    """Two argon atoms (UFF ``Ar4+4``, no bonded term: the rule gives 1 1 1) in ``cell``."""
    return Structure.from_cell([18, 18], [[0.3, 0.4, 0.5], [1.9, 2.2, 1.4]], cell, pbc=(True, True, True))


def ph3(angle_deg):
    """PH₃ with P–H 1.42 Å and every H–P–H angle ``angle_deg`` (C3v), as a molecule."""
    _ase()
    t = math.radians(angle_deg)
    # the H atoms on a cone around z: cos(H-P-H) = 1 - 1.5 sin^2(theta) for the cone half-angle theta
    st = math.sqrt((1 - math.cos(t)) / 1.5)
    ct = math.sqrt(1 - st * st)
    hs = [[1.42 * st * math.cos(2 * math.pi * k / 3), 1.42 * st * math.sin(2 * math.pi * k / 3), -1.42 * ct]
          for k in range(3)]
    return Structure.from_cell([15, 1, 1, 1], [[0.0, 0.0, 0.0]] + hs, None, pbc=(False, False, False))


STRUCTURES = {"EC": ec, "diamond": diamond, "hBN": hbn, "polyacetylene": polyacetylene, "SOD": sod}
# (golden id, structure, kind, force field, user values): 5 structures x SP/OPT/MD, diamond OPT box relax, EC MD NH
CASES = [("%s-%s" % (sid, k.lower()), sid, k, "UFF4MOF", {}) for sid in STRUCTURES for k in ("SP", "OPT", "MD")]
CASES += [("diamond-opt-boxrelax-uff", "diamond", "OPT", "UFF", {"lammps.box_relax": True}),
          ("EC-md-nh", "EC", "MD", "UFF4MOF", {"md.thermostat": "nose-hoover"})]


# --- the caller's side: validated settings, as the real path builds them (CS4) -----------------------------------

def settings_for(kind, values=None, *, parent=None):
    sel = PartialSelection(code="lammps", calc_type=kind, extra=FF)
    specs = schema.specs_for(sel)
    resolved, refusals = schema.validate_with_origins(specs, dict(values or {}), sel, parent_values=parent,
                                                      draw_seed=True)
    assert not refusals, refusals
    prov = schema.provenance_settings(resolved, specs)
    return {**{k: r.value for k, r in resolved.items() if r.value is not None}, "options": prov["options"]}


def calc_for(kind, values=None, ff="UFF4MOF", md=None, material=None):
    md = md if md is not None else (MDIntent() if kind == "MD" else None)
    settings = settings_for(kind, values)
    if material:
        settings["material_id"] = material
    return CalculationSpec(method=descriptor(ff), calc_type=kind, code="lammps", md=md, settings=settings)


def write(backend, tmp_path, structure, kind="SP", values=None, ff="UFF4MOF", md=None, tag="w", material=None):
    work = tmp_path / tag
    paths = backend.write_input(calc_for(kind, values, ff, md, material), work, structure=structure, parent=None,
                                job_name="job")
    return work, paths


def sidecar(work):
    return json.loads((work / "job.mace.json").read_text(encoding="utf-8"))


def lines_of(work, suffix=".lmp"):
    return (work / ("job" + suffix)).read_text(encoding="utf-8").splitlines()


def commands(work):
    return [ln.split()[0] for ln in lines_of(work) if ln.strip() and not ln.startswith("#")]


def args_of(work, command):
    return [ln.split()[1:] for ln in lines_of(work) if ln.split()[:1] == [command]]


def section(work, name):
    """The rows of a data-file section (the lines after its keyword and blank line, up to the next blank)."""
    rows, lines = [], lines_of(work, ".data")
    for i, ln in enumerate(lines):
        if ln.split("#")[0].strip() == name:
            for row in lines[i + 2:]:
                if not row.strip():
                    break
                rows.append(row.split("#")[0].split())
            break
    return rows


def header_count(work, word):
    for ln in lines_of(work, ".data")[1:]:
        parts = ln.split()
        if len(parts) >= 2 and " ".join(parts[1:]) == word:
            return int(parts[0])
    return 0


def refused(fn):
    with pytest.raises(RefusedError) as exc:
        fn()
    return [r.reason for r in exc.value.refusals]


# --- 1. golden inputs ---------------------------------------------------------------------------------------------

def _normal(text):
    """The version out of the text: the running one anywhere, and any version on a ``# MACE <x.y.z> LAMMPS`` line
    (the stored goldens keep the version they were written with)."""
    import mace
    return re.sub(r"^# MACE \S+ LAMMPS", "# MACE <version> LAMMPS", text.replace(mace.__version__, "<version>"),
                  flags=re.M)


def _tokens(text):
    return re.findall(r'[^\s\[\]{},:"]+|[\[\]{},:"]', text)


def without_inputs_text(side):
    """The run record ``side`` without ``run.inputs`` (work order D6), after checking that key by the writer's rule:
    one entry per input written (``job.lmp`` main, ``job.data`` data), each sha256 recomputed from the file."""
    import hashlib
    from mace.core.identity import canonical_json
    data = json.loads(side.read_text(encoding="utf-8"))
    inputs = data["run"].pop("inputs")
    assert inputs == [{"file": name, "role": role, "sha256": hashlib.sha256((side.parent / name).read_bytes())
                       .hexdigest()} for name, role in (("job.lmp", "main"), ("job.data", "data"))], inputs
    return canonical_json(data) + "\n"


def same_tokens(got, want):
    """Token-wise: the same tokens in the same order; numeric tokens within TOKEN_TOL relative (absolute at 0)."""
    a, b = _tokens(_normal(got)), _tokens(_normal(want))
    if len(a) != len(b) or got.count("\n") != want.count("\n"):
        return "token or line count %d/%d vs %d/%d" % (len(a), got.count("\n"), len(b), want.count("\n"))
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if NUMBER.fullmatch(x) and NUMBER.fullmatch(y):
            fx, fy = float(x), float(y)
            if abs(fx - fy) <= TOKEN_TOL * max(abs(fx), abs(fy)) or abs(fx - fy) <= TOKEN_TOL:
                continue
        return "token %d: %r vs %r" % (i, x, y)
    return ""


def _stored(folder, name):
    plain, packed = folder / name, folder / (name + ".gz")
    if packed.is_file():
        return gzip.decompress(packed.read_bytes()).decode("utf-8")
    return plain.read_text(encoding="utf-8")


def _store(folder, name, text):
    folder.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    for old in (folder / name, folder / (name + ".gz")):
        if old.exists():
            old.unlink()
    if len(data) > GZIP_ABOVE:
        (folder / (name + ".gz")).write_bytes(gzip.compress(data, mtime=0))
    else:
        (folder / name).write_bytes(data)


@pytest.mark.parametrize("gid,sid,kind,ff,values", CASES, ids=[c[0] for c in CASES])
def test_golden_inputs(lammps, tmp_path, seed777, gid, sid, kind, ff, values):
    # the material id as the real path gives it (material_id_from_file): the structure hash's fallback reads the
    # CIF's last digits, which differ between ASE releases
    work, paths = write(lammps, tmp_path, STRUCTURES[sid](), kind, values, ff, material=sid)
    assert [p.name for p in paths] == ["job.lmp", "job.data", "job.mace.json"]
    folder = GOLDEN / gid
    for p in paths:
        text = p.read_text(encoding="utf-8")
        if p.name.endswith(".mace.json"):        # run.inputs by the writer's rule, not in the golden (work order D6)
            text = without_inputs_text(p)
        if REGEN:
            _store(folder, p.name, text)
            continue
        assert (folder / p.name).is_file() or (folder / (p.name + ".gz")).is_file(), \
            "no golden %s/%s: MACE_REGEN_LAMMPS_GOLDEN=1 writes it (tests/data/lammps/golden_inputs/README.md)" \
            % (gid, p.name)
        assert same_tokens(text, _stored(folder, p.name)) == "", (gid, p.name, same_tokens(text, _stored(folder,
                                                                                                         p.name)))


def test_golden_folder_budget():
    """PLX-9's budget: ``golden_inputs/`` at most 400 KiB on disk (PL-HP1 keeps 600 KiB of the 1 MB); no
    stored file above ``GZIP_ABOVE`` uncompressed."""
    files = [p for p in GOLDEN.rglob("*") if p.is_file()]
    assert files, "no goldens"
    assert sum(p.stat().st_size for p in files) <= 400 * 1024
    assert all(p.stat().st_size <= GZIP_ABOVE for p in files if p.suffix != ".gz")
    assert {p.parent.name for p in files if p.name != "README.md"} == {c[0] for c in CASES}


# --- 2. the supercell rule ----------------------------------------------------------------------------------------

def formula_rule(structure, ff="UFF4MOF", stretch=1.1):
    """LK12 on the typer's own Topology, independently of write.py: n_i = max(1, ceil(2 k r_max s / w_i))."""
    from mace.codes.lammps import uff_types
    topo = uff_types.topology(structure, ff)
    lat = structure.lattice
    r_max = 0.0
    for i, j, s, _ in topo.bonds:
        d = [structure.positions[j][x] - structure.positions[i][x]
             + sum(s[a] * lat[a][x] for a in range(3) if lat[a] is not None) for x in range(3)]
        r_max = max(r_max, math.sqrt(sum(v * v for v in d)))
    k = 3 if topo.torsions else 2 if (topo.angles or topo.inversions) else 1 if topo.bonds else 0

    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

    def norm(u):
        return math.sqrt(sum(x * x for x in u))
    per = [v is not None for v in lat]
    widths = [None, None, None]
    if all(per):
        vol = abs(sum(lat[0][x] * cross(lat[1], lat[2])[x] for x in range(3)))
        widths = [vol / norm(cross(lat[(i + 1) % 3], lat[(i + 2) % 3])) for i in range(3)]
    elif per[:2] == [True, True]:
        area = norm(cross(lat[0], lat[1]))
        widths = [area / norm(lat[1]), area / norm(lat[0]), None]
    elif per[0]:
        widths = [norm(lat[0]), None, None]
    return [max(1, math.ceil(2 * k * r_max * stretch / w)) if w else 1 for w in widths], r_max, k


def test_rule_diamond_hbn_ec(lammps, tmp_path):
    # LK15 (stretch 1.1, LC3): diamond r_max 1.5445 Å, k = 3, w 2.0593 Å: 2·3·1.5445·1.1 = 10.19 Å,
    # 10.19 / 2.0593 = 4.95 -> 5 5 5, M = 125, 250 atoms
    work, _ = write(lammps, tmp_path, diamond(), tag="dia")
    rec = sidecar(work)["lammps"]
    assert (rec["supercell"], rec["multiplicity"], rec["n_input_atoms"]) == ([5, 5, 5], 125, 2)
    assert header_count(work, "atoms") == 250 and "supercell 5 5 5" in lines_of(work)[0]
    # LK15: hBN r_max 1.4457 Å, w 2.1685 Å: 2·3·1.4457·1.1 = 9.54 Å, 9.54 / 2.1685 = 4.40 -> 5 x 5 (1 along c)
    work, _ = write(lammps, tmp_path, hbn(), tag="hbn")
    assert sidecar(work)["lammps"]["supercell"] == [5, 5, 1] and header_count(work, "atoms") == 50
    # LK15: a molecule is never replicated
    work, _ = write(lammps, tmp_path, ec(), tag="ec")
    assert sidecar(work)["lammps"]["supercell"] == [1, 1, 1] and header_count(work, "atoms") == 10


@pytest.mark.parametrize("factory", [polyacetylene, sod, ec_in_box, diamond, hbn])
def test_rule_against_the_formula(lammps, tmp_path, factory):
    s = factory()
    want, r_max, k = formula_rule(s)
    work, _ = write(lammps, tmp_path, s)
    rec = sidecar(work)["lammps"]
    assert rec["supercell"] == want, (r_max, k)
    assert rec["multiplicity"] == want[0] * want[1] * want[2]
    assert header_count(work, "atoms") == rec["multiplicity"] * len(s.numbers)


def test_ec_in_box_is_one_cell(lammps, tmp_path):
    # the decision-58 fixture: r_max 1.5308 Å (EC's ring C-C), k = 3: 2·3·1.5308·1.1 = 10.10 Å < 16 Å -> 1 1 1
    assert formula_rule(ec_in_box())[0] == [1, 1, 1]


def test_stretch_is_adjustable(lammps, tmp_path):
    # stretch 2.0 on the 16 Å EC box: 2·3·1.5308·2.0 = 18.37 Å > 16 Å -> 2 2 2
    work, _ = write(lammps, tmp_path, ec_in_box(), values={"lammps.supercell_stretch": 2.0})
    opts = sidecar(work)["run"]["options"]
    assert sidecar(work)["lammps"]["supercell"] == [2, 2, 2]
    assert opts["lammps.supercell_stretch"] == {"value": 2.0, "origin": "user", "note": opts[
        "lammps.supercell_stretch"]["note"]}
    work, _ = write(lammps, tmp_path, ec_in_box(), tag="default")
    assert sidecar(work)["run"]["options"]["lammps.supercell_stretch"]["value"] == 1.1


def test_user_supercell_below_the_rule_is_rs1(lammps, tmp_path):
    work = tmp_path / "rs1"
    reasons = refused(lambda: lammps.write_input(calc_for("SP", {"lammps.supercell": (4, 5, 5)}), work,
                                                 structure=diamond(), job_name="job"))
    assert reasons == [caps.rs1((4, 5, 5), (5, 5, 5))]
    assert not work.exists() or not any(work.iterdir())


def test_supercell_on_a_non_periodic_axis_is_rs2(lammps, tmp_path):
    work = tmp_path / "rs2"
    reasons = refused(lambda: lammps.write_input(calc_for("SP", {"lammps.supercell": (2, 2, 2)}), work,
                                                 structure=polyacetylene(), job_name="job"))
    assert reasons == [caps.rs2(1)]
    assert not work.exists() or not any(work.iterdir())


def test_user_supercell_at_or_above_the_rule_is_written(lammps, tmp_path):
    work, _ = write(lammps, tmp_path, diamond(), values={"lammps.supercell": (5, 6, 5)})
    rec = sidecar(work)
    assert rec["lammps"]["supercell"] == [5, 6, 5]
    assert rec["run"]["options"]["lammps.supercell"]["origin"] == "user"


# --- 3. the frame -------------------------------------------------------------------------------------------------

def _box(work):
    rec = sidecar(work)["lammps"]
    b = rec["box"]
    return rec, b, [[b["xhi"] - b["xlo"], 0.0, 0.0], [b["xy"], b["yhi"] - b["ylo"], 0.0],
                    [b["xz"], b["yz"], b["zhi"] - b["zlo"]]]


def supercell_positions(structure, n):
    """LK14 construction, independently of write.py: copy c = (c1 n2 + c2) n3 + c3, x_i + c1 a + c2 b + c3 c."""
    out = []
    lat = [v if v is not None else (0.0, 0.0, 0.0) for v in structure.lattice]
    for c1 in range(n[0]):
        for c2 in range(n[1]):
            for c3 in range(n[2]):
                for p in structure.positions:
                    out.append([p[x] + c1 * lat[0][x] + c2 * lat[1][x] + c3 * lat[2][x] for x in range(3)])
    return out


def round_trip(work, structure):
    """LK10 reading back with img = 0: x = R^T (x_written + W L), compared with the LK14 supercell."""
    rec, b, L = _box(work)
    R, W = rec["rotation"], rec["wrap"]
    atoms = {int(r[0]): [float(v) for v in r[4:7]] for r in section(work, "Atoms")}
    want = supercell_positions(structure, rec["supercell"])
    worst = 0.0
    for i, x in sorted(atoms.items()):
        w = W[i - 1]
        xl = [x[k] + sum(w[a] * L[a][k] for a in range(3)) for k in range(3)]
        back = [sum(R[r][k] * xl[r] for r in range(3)) for k in range(3)]
        worst = max(worst, max(abs(back[k] - want[i - 1][k]) for k in range(3)))
    return worst, rec, b


@pytest.mark.parametrize("sid", list(STRUCTURES))
def test_round_trip_and_tilts(lammps, tmp_path, sid):
    s = STRUCTURES[sid]()
    work, _ = write(lammps, tmp_path, s)
    worst, rec, b = round_trip(work, s)
    assert worst <= ROUND_TRIP_A, worst
    lx, ly = b["xhi"] - b["xlo"], b["yhi"] - b["ylo"]
    assert abs(b["xy"]) <= lx / 2 and abs(b["xz"]) <= lx / 2 and abs(b["yz"]) <= ly / 2
    if s.periodicity == 2:       # I2: a along x, b in xy with b_y > 0; no tilt out of the plane
        assert rec["rotation"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        assert ly > 0 and b["xz"] == 0.0 and b["yz"] == 0.0


def test_left_handed_and_tilted_cells(lammps, tmp_path):
    _ase()
    left = argon([[4.0, 0.0, 0.0], [0.0, 0.0, 4.5], [0.0, 5.0, 0.0]])          # det < 0
    work, _ = write(lammps, tmp_path, left, tag="left")
    worst, rec, _ = round_trip(work, left)
    assert rec["flip_c"] is True and worst <= ROUND_TRIP_A
    tilted = argon([[3.0, 0.0, 0.0], [7.3, 3.1, 0.0], [4.4, -6.2, 3.3]])
    work, _ = write(lammps, tmp_path, tilted, tag="tilted")
    worst, rec, b = round_trip(work, tilted)
    assert worst <= ROUND_TRIP_A and rec["flip_c"] is False
    assert rec["basis"] != [[1, 0, 0], [0, 1, 0], [0, 0, 1]]          # the reduction changed the vectors
    lx, ly = b["xhi"] - b["xlo"], b["yhi"] - b["ylo"]
    assert abs(b["xy"]) <= lx / 2 and abs(b["xz"]) <= lx / 2 and abs(b["yz"]) <= ly / 2


def test_hbn_tilt_is_snapped(lammps, tmp_path):
    # hBN 5 x 5: lx = 5 a, xy = 5 b_x = -lx/2 (b = (-a/2, a sqrt(3)/2)); written exactly -lx/2 (LK10 snap rule)
    work, _ = write(lammps, tmp_path, hbn())
    tilt = next(ln.split() for ln in lines_of(work, ".data") if ln.endswith("xy xz yz"))
    xlo, xhi = next(ln.split()[:2] for ln in lines_of(work, ".data") if ln.endswith("xlo xhi"))
    assert float(tilt[0]) == -(float(xhi) - float(xlo)) / 2


# --- 4. the style mapping -----------------------------------------------------------------------------------------

def expected_terms(structure, ff="UFF4MOF"):
    """Every written coefficient tuple and its count per input cell, from uff.Terms x kappa x the LK19 factor."""
    from mace.calculators import uff, uff_typing
    from mace.codes.lammps import uff_types
    topo = uff_types.topology(structure, ff)
    t = uff.Terms(topo, structure.numbers)
    bonds = Counter((0.5 * float(k) * KAPPA, float(r0)) for k, r0 in zip(t.b_k, t.b_r0))
    sign = {1: 1, 2: -1, 3: -1, 4: 1}            # LK19: B = +1, -1, -1, +1 for n = 1-4
    angles = Counter()
    for K, c0, c1, c2, o in zip(t.a_K, t.a_C0, t.a_C1, t.a_C2, t.a_order):
        if o == 0:
            angles[("fourier", float(K) * KAPPA, float(c0), float(c1), float(c2))] += 1
        else:
            angles[("cosine/periodic", float(K) * KAPPA / 2, sign[int(o)], int(o))] += 1
    dihedrals = Counter((float(V) / 2 * KAPPA, -int(round(float(c))), int(n)) for V, n, c in zip(t.t_V, t.t_n, t.t_c))
    impropers, seen = Counter(), set()
    for (_, j, _, _, _, _, _, K, c0, c1, c2) in topo.inversions:
        if j not in seen:                       # one improper per center: its first entry (LK19)
            seen.add(j)
            impropers[(K * KAPPA, c0, c1, c2, 1)] += 1
    tab = uff_typing.table(topo.mode)
    labels = list(dict.fromkeys(topo.types))
    pairs = {}
    for a in range(len(labels)):
        for b in range(a, len(labels)):
            x = math.sqrt(tab[labels[a]][2] * tab[labels[b]][2])
            d = math.sqrt(tab[labels[a]][3] * tab[labels[b]][3])
            pairs[(a + 1, b + 1)] = (d * KAPPA, x / 2 ** (1 / 6))
    return {"bonds": bonds, "angles": angles, "dihedrals": dihedrals, "impropers": impropers}, pairs, labels, topo


def _close(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(y, str) or isinstance(x, str):
            if x != y:
                return False
        elif abs(float(x) - float(y)) > PRINTED * max(abs(float(y)), 1e-300):
            return False
    return True


def written_terms(work):
    """{section: ({type: coefficient tuple}, Counter of the data file's term types)} as written."""
    coeffs = {}
    styles = args_of(work, "angle_style")
    hybrid = bool(styles) and styles[0][0] == "hybrid"
    for word, key in (("bond_coeff", "bonds"), ("angle_coeff", "angles"), ("dihedral_coeff", "dihedrals"),
                      ("improper_coeff", "impropers")):
        table = {}
        for r in args_of(work, word):
            vals = r[1:]
            if key == "angles":
                style, vals = (vals[0], vals[1:]) if hybrid else (styles[0][0], vals)
                vals = [style, float(vals[0]), int(vals[1]), int(vals[2])] if style == "cosine/periodic" \
                    else [style] + [float(v) for v in vals]
            elif key == "dihedrals":
                vals = [float(vals[0]), int(vals[1]), int(vals[2])]
            elif key == "impropers":
                vals = [float(v) for v in vals[:4]] + [int(vals[4])]
            else:
                vals = [float(v) for v in vals]
            table[int(r[0])] = tuple(vals)
        name = {"bonds": "Bonds", "angles": "Angles", "dihedrals": "Dihedrals", "impropers": "Impropers"}[key]
        counts = Counter(int(row[1]) for row in section(work, name))
        coeffs[key] = (table, counts)
    return coeffs


@pytest.mark.parametrize("factory", [ec, diamond, hbn, polyacetylene, sod, lambda: ph3(85.0)],
                         ids=["EC", "diamond", "hBN", "polyacetylene", "SOD", "PH3"])
def test_coefficients_are_uff_terms(lammps, tmp_path, factory):
    s = factory()
    expect, pairs, labels, topo = expected_terms(s)
    work, _ = write(lammps, tmp_path, s)
    M = sidecar(work)["lammps"]["multiplicity"]
    got = written_terms(work)
    for key, want in expect.items():
        table, counts = got[key]
        assert len(table) == len(set(table.values())), key                 # one type per distinct coefficient text
        assert sum(want.values()) * M == sum(counts.values()), key
        for tup, n in want.items():
            match = [t for t, vals in table.items() if _close(vals, tup)]
            assert len(match) == 1, (key, tup, table)
            assert counts[match[0]] == sum(m for u, m in want.items() if _close(table[match[0]], u)) * M, key
        assert set(counts) == set(table), key
    # every type pair i <= j, epsilon = D_ij kappa, sigma = x_ij / 2^(1/6)
    pc = {(int(a[0]), int(a[1])): (float(a[2]), float(a[3])) for a in args_of(work, "pair_coeff")}
    assert len(pc) == len(labels) * (len(labels) + 1) // 2
    for ij, (eps, sig) in pairs.items():
        assert _close(pc[ij], (eps, sig)), ij
    # empty sections and their styles are not written
    for key, style, sec in (("bonds", "bond_style", "Bonds"), ("angles", "angle_style", "Angles"),
                            ("dihedrals", "dihedral_style", "Dihedrals"), ("impropers", "improper_style",
                                                                           "Impropers")):
        assert bool(expect[key]) == bool(args_of(work, style)) == bool(section(work, sec)), key
    # hybrid only with both angle styles
    kinds = {t[0] for t in expect["angles"]}
    styles = args_of(work, "angle_style")
    if kinds:
        assert styles == [["hybrid", "fourier", "cosine/periodic"]] if len(kinds) == 2 else styles == [sorted(kinds)]
    # types per UFF label in order of first appearance, masses at .10g
    masses = section(work, "Masses")
    tm = sidecar(work)["lammps"]["type_map"]
    assert [m["uff_type"] for m in tm] == labels and [int(r[0]) for r in masses] == list(range(1, len(labels) + 1))
    from ase.data import atomic_masses
    for row, entry in zip(masses, tm):
        z = next(n for n, t in zip(s.numbers, topo.types) if t == entry["uff_type"])
        assert row[1] == format(float(atomic_masses[z]), ".10g")
    assert all(not ln.split()[0].endswith("Coeffs") for ln in lines_of(work, ".data") if ln.strip())


# REV-W17 finding 13: the written files must not depend on the order ase's neighbor search returns pairs in
SHUFFLE_SEEDS = (1, 2, 3, 4, 5, 6)


def _shuffled_neighbor_list(monkeypatch, seed):
    import random
    import ase.neighborlist as nl
    real = nl.neighbor_list

    def shuffled(quantities, *a, **k):
        out = real(quantities, *a, **k)
        idx = list(range(len(out[0])))
        random.Random(seed).shuffle(idx)
        return tuple(q[idx] for q in out)
    monkeypatch.setattr(nl, "neighbor_list", shuffled)
    return real


def _same_files_under_shuffles(lammps, tmp_path, monkeypatch, sid):
    import ase.neighborlist as nl
    s = STRUCTURES[sid]()
    differ = []
    for kind in ("SP", "OPT", "MD"):
        ref, paths = write(lammps, tmp_path, s, kind, material=sid, tag="ref-" + kind)
        real = nl.neighbor_list
        for seed in SHUFFLE_SEEDS:
            _shuffled_neighbor_list(monkeypatch, seed)
            work, _ = write(lammps, tmp_path, s, kind, material=sid, tag="s%d-%s" % (seed, kind))
            monkeypatch.setattr(nl, "neighbor_list", real)
            differ += [(kind, seed, p.name) for p in paths
                       if (work / p.name).read_bytes() != p.read_bytes()]
    return differ


@pytest.mark.parametrize("sid", list(STRUCTURES))
def test_files_do_not_depend_on_the_neighbor_order(lammps, tmp_path, monkeypatch, seed777, sid):
    _ase()
    assert _same_files_under_shuffles(lammps, tmp_path, monkeypatch, sid) == []


def test_polyacetylene_bond_orders_do_not_depend_on_the_neighbor_order():
    """``uff_typing.bond_orders`` reads each atom's neighbors sorted: every shuffle of the neighbor lists gives
    the same orders, and each C carries one C=C and one C-C bond to its chain neighbors (trans-polyacetylene's
    alternating chain, the textbook structure the suite's 1D example is)."""
    _ase()
    import random
    from mace.calculators import uff_typing as U
    from mace.codes.lammps import uff_types
    atoms = uff_types.atoms_for_typing(polyacetylene())
    z = [int(x) for x in atoms.numbers]
    nbrs = U.find_bonds(atoms)
    rings = U.find_rings(nbrs, z)
    arom = U.aromatic_rings(atoms, nbrs, rings)
    types, _, carbox = U.assign_types(atoms, nbrs, rings, arom, "uff4mof")
    ref = U.bond_orders(atoms, nbrs, types, rings, arom, carbox, "uff4mof")
    for seed in SHUFFLE_SEEDS:
        rnd = random.Random(seed)
        shuffled = [rnd.sample(x, len(x)) for x in nbrs]
        assert U.bond_orders(atoms, shuffled, types, rings, arom, carbox, "uff4mof") == ref, seed
    carbons = [i for i in range(len(z)) if z[i] == 6]
    assert carbons
    for i in carbons:
        assert sorted(ref[U._pair_key(i, j, s)] for j, s in nbrs[i] if z[j] == 6) == [1.0, 2.0], i


def test_kappa_is_mace_constants():
    # LK18: 0.04336410424180094 eV per kcal/mol (CALORIE_J * KJ_MOL_TO_EV)
    assert lw.KCAL_MOL_TO_EV == KAPPA
    assert abs(KAPPA - 0.04336410424180094) < 1e-17


def test_improper_sign_flag(lammps, tmp_path):
    # LK20 row 4: a group-15 center with a bond angle below 90 degrees sets the flag; 93.5 degrees and hBN do not
    work, _ = write(lammps, tmp_path, ph3(85.0), tag="p85")
    assert json.loads(sidecar(work)["run"]["flags_json"]).get("improper_sign_mismatch") is True
    assert args_of(work, "improper_style") == [["fourier"]]
    work, _ = write(lammps, tmp_path, ph3(93.5), tag="p93")
    assert "improper_sign_mismatch" not in json.loads(sidecar(work)["run"]["flags_json"])
    work, _ = write(lammps, tmp_path, hbn(), tag="hbn")
    assert "improper_sign_mismatch" not in json.loads(sidecar(work)["run"]["flags_json"])


# --- 5. the input script ------------------------------------------------------------------------------------------

HEAD = ["units", "atom_style", "boundary", "read_data", "pair_style", "pair_coeff"]
TAIL = ["thermo_style", "thermo_modify", "thermo_modify", "run", "write_dump", "write_data"]
FINAL_THERMO = "step pe evdwl ebond eangle edihed eimp press pxx pyy pzz pxy pxz pyz vol".split()
OPT_THERMO = "step pe evdwl ebond eangle edihed eimp fmax fnorm press vol".split()
MD_THERMO = "step time temp pe ke etotal press vol density evdwl ebond eangle edihed eimp".split()


def _dedup(seq):
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def test_script_sp(lammps, tmp_path):
    work, _ = write(lammps, tmp_path, diamond())
    lines = lines_of(work)
    assert lines[0].startswith("# MACE ") and "LAMMPS input: job (SP, UFF4MOF, 3D, supercell 5 5 5)" in lines[0]
    cmds = _dedup(commands(work))
    assert cmds == HEAD + ["bond_style", "bond_coeff", "angle_style", "angle_coeff", "dihedral_style",
                           "dihedral_coeff", "special_bonds"] + ["thermo_style", "thermo_modify", "run",
                                                                 "write_dump", "write_data"]
    for ln in lines[1:]:
        assert re.match(r"^[a-z_]+ +\S", ln) and len(ln.split()[0]) < 16 and ln[16] != " " and "#" not in ln, ln
    assert args_of(work, "units") == [["metal"]] and args_of(work, "atom_style") == [["full"]]
    assert args_of(work, "boundary") == [["p", "p", "p"]] and args_of(work, "read_data") == [["job.data"]]
    assert args_of(work, "pair_style") == [["lj/charmm/coul/charmm", "11", "12.5"]]
    assert args_of(work, "special_bonds") == [["lj", "0.0", "0.0", "1.0"]]
    assert args_of(work, "thermo_style") == [["custom"] + FINAL_THERMO]
    mods = args_of(work, "thermo_modify")
    assert mods[0] == ["format", "float", "%.15g"]
    assert mods[1] == [w for k in FINAL_THERMO for w in ("colname", k, k)]
    assert args_of(work, "run") == [["0"]]
    assert args_of(work, "write_dump") == [["all", "custom", "job_final.lammpstrj", "id", "type", "element", "x", "y",
                                            "z", "ix", "iy", "iz", "fx", "fy", "fz", "modify", "sort", "id",
                                            "element", "C", "format", "float", "%.15g"]]
    assert args_of(work, "write_data") == [["job_final.data", "nocoeff"]]
    for word in ("neighbor", "neigh_modify", "pair_modify"):
        assert word not in commands(work)
    assert not [m for m in mods if m[:1] == ["norm"]]


@pytest.mark.parametrize("sid,boundary", [("EC", "m m m"), ("hBN", "p p m"), ("polyacetylene", "p m m")])
def test_boundaries(lammps, tmp_path, sid, boundary):
    work, _ = write(lammps, tmp_path, STRUCTURES[sid]())
    assert args_of(work, "boundary") == [boundary.split()]
    has_tilt = any(ln.endswith("xy xz yz") for ln in lines_of(work, ".data"))
    assert has_tilt == (sid == "hBN")


def test_script_opt(lammps, tmp_path):
    work, _ = write(lammps, tmp_path, diamond(), "OPT")
    cmds = _dedup(commands(work))
    body = cmds[cmds.index("special_bonds") + 1:]
    assert body == ["min_style", "min_modify", "thermo_style", "thermo_modify", "thermo", "dump", "dump_modify",
                    "minimize", "undump"] + TAIL[:1] + ["thermo_modify", "run", "write_dump", "write_data"]
    assert args_of(work, "min_style") == [["cg"]] and args_of(work, "min_modify") == [["norm", "two"]]
    assert args_of(work, "thermo_style")[0] == ["custom"] + OPT_THERMO
    # C8 = max(1, ceil(500 / 50)) = 10; C7 = 10 x 500 = 5000; etol 0.0, ftol 0.02 (the G11/G13/G14 rows)
    assert args_of(work, "thermo") == [["10"]]
    assert args_of(work, "dump") == [["mace_traj", "all", "custom", "10", "job.lammpstrj", "id", "type", "element",
                                      "x", "y", "z", "ix", "iy", "iz", "fx", "fy", "fz"]]
    assert args_of(work, "dump_modify") == [["mace_traj", "sort", "id", "element", "C", "format", "float", "%.15g"]]
    assert args_of(work, "minimize") == [["0", "0.02", "500", "5000"]]
    assert "fix" not in cmds and "variable" not in cmds
    work, _ = write(lammps, tmp_path, diamond(), "OPT", {"min.force_norm": "max", "min.algorithm": "sd"}, tag="max")
    assert args_of(work, "min_modify") == [["norm", "max"]] and args_of(work, "min_style") == [["sd"]]
    # REV-W17 nit 30: LAMMPS's third norm (min_modify.rst "norm value = two or inf or max", inf = the largest
    # force component)
    work, _ = write(lammps, tmp_path, diamond(), "OPT", {"min.force_norm": "inf"}, tag="inf")
    assert args_of(work, "min_modify") == [["norm", "inf"]]


def _box_block(work):
    lines = lines_of(work)
    i = next(n for n, ln in enumerate(lines) if ln.startswith("minimize"))
    j = next(n for n, ln in enumerate(lines) if ln.startswith("undump"))
    return lines[i:j]


def test_box_relax_3d(lammps, tmp_path):
    # C6 1.0 GPa = 10000 bar; tolerance 0.1 GPa = 1000 bar (x 1e4, mace.core.units BAR_TO_GPA)
    work, _ = write(lammps, tmp_path, diamond(), "OPT", {"lammps.box_relax": True, "lammps.box_relax_pressure": 1.0,
                                                         "lammps.box_relax_pressure_tol": 0.1})
    assert args_of(work, "fix") == [["mace_relax", "all", "box/relax", "tri", "10000"]]
    cmds = commands(work)
    assert cmds.index("fix") < cmds.index("minimize") and cmds[cmds.index("undump") + 1] == "unfix"
    assert args_of(work, "unfix") == [["mace_relax"]]
    block = _box_block(work)
    assert block[0].split()[1:] == ["0", "0.02", "500", "5000"]
    assert [ln.split()[0] for ln in block[1:]] == ["variable"] * 5 + ["print", "if", "print"]
    assert block[1].split()[1:] == ["mace_dx", "equal", "abs(pxx-10000)"]
    assert block[2].split()[1:] == ["mace_dy", "equal", "abs(pyy-10000)"]
    assert block[3].split()[1:] == ["mace_dz", "equal", "abs(pzz-10000)"]
    assert block[6] == block[8]
    assert block[6].split(None, 1)[1] == '"MACE box relax: max deviation ${mace_dev} bar"'
    assert block[7].split(None, 1)[1] == '"${mace_dev} > 1000" then "minimize 0 0.02 500 5000"'
    assert lines_of(work)[0].endswith("(OPT, UFF4MOF, 3D, supercell 5 5 5)")


def test_box_relax_2d(lammps, tmp_path):
    # LC4: a slab relaxes in plane to zero stress; default tolerance 0.05 GPa = 500 bar
    work, _ = write(lammps, tmp_path, hbn(), "OPT", {"lammps.box_relax": True})
    assert args_of(work, "fix") == [["mace_relax", "all", "box/relax", "x", "0.0", "y", "0.0", "xy", "0.0",
                                     "couple", "none"]]
    block = _box_block(work)
    assert [ln.split()[0] for ln in block[1:]] == ["variable"] * 3 + ["print", "if", "print"]
    assert block[1].split()[1:] == ["mace_dx", "equal", "abs(pxx)"]
    assert block[2].split()[1:] == ["mace_dy", "equal", "abs(pyy)"]
    assert block[5].split(None, 1)[1].startswith('"${mace_dev} > 500" then "minimize ')
    opts = sidecar(work)["run"]["options"]
    assert opts["lammps.box_relax_pressure"]["value"] == 0.0
    assert opts["lammps.box_relax_pressure_tol"] == {"value": 0.05, "origin": "deviation",
                                                     "note": opts["lammps.box_relax_pressure_tol"]["note"]}


def _md_seed(work):
    return int(args_of(work, "velocity")[0][3])


def test_script_md_langevin(lammps, tmp_path, seed777):
    work, _ = write(lammps, tmp_path, ec(), "MD")
    cmds = _dedup(commands(work))
    body = cmds[cmds.index("special_bonds") + 1:]
    assert body == ["timestep", "compute_modify", "velocity", "fix", "thermo_style", "thermo_modify", "thermo",
                    "dump", "dump_modify", "run", "undump", "unfix", "thermo_style", "thermo_modify", "run",
                    "write_dump", "write_data"]
    # G2 1.0 fs = 0.001 ps; G1 298.15 K; seed 777 -> 1 + 777 mod 899000000 = 778; G7 maxwell-boltzmann -> gaussian;
    # rot yes for a molecule; G5 0.01/fs -> damp 100 fs = 0.1 ps; G8 10; G3 1000
    assert args_of(work, "timestep") == [["0.001"]]
    assert args_of(work, "compute_modify") == [["thermo_temp", "extra/dof", "0"]]
    assert args_of(work, "velocity") == [["all", "create", "298.15", "778", "dist", "gaussian", "mom", "yes", "rot",
                                          "yes", "temp", "thermo_temp"]]
    assert args_of(work, "fix") == [["mace_nve", "all", "nve"], ["mace_tstat", "all", "langevin", "298.15",
                                                                 "298.15", "0.1", "778"]]
    assert args_of(work, "thermo_style")[0] == ["custom"] + MD_THERMO and args_of(work, "thermo") == [["10"]]
    assert args_of(work, "dump")[0][3:] == ["10", "job.lammpstrj", "id", "type", "element", "x", "y", "z", "ix", "iy",
                                            "iz"]
    assert args_of(work, "run") == [["1000"], ["0"]]
    assert args_of(work, "unfix") == [["mace_tstat"], ["mace_nve"]]
    cmds = commands(work)
    assert cmds.index("unfix") < cmds.index("write_dump")
    rec = sidecar(work)
    assert (rec["lammps"]["seed"], rec["lammps"]["seed_lammps"]) == (777, 778)
    work, _ = write(lammps, tmp_path, hbn(), "MD", tag="slab")
    assert args_of(work, "velocity")[0][9] == "no"


def test_script_md_nose_hoover(lammps, tmp_path, seed777):
    work, _ = write(lammps, tmp_path, ec(), "MD", {"md.thermostat": "nose-hoover", "md.velocity_init": "uniform"})
    # a molecule never starts to rotate under fix nvt: 3 + 3 degrees of freedom less (tests/test_lammps_md_dof.py)
    assert args_of(work, "compute_modify") == [["thermo_temp", "extra/dof", "6"], ["mace_tstat_temp", "extra/dof", "6"]]
    assert args_of(work, "velocity") == [["all", "create", "298.15", "778", "dist", "uniform", "mom", "yes", "rot",
                                          "yes", "temp", "thermo_temp"]]
    assert args_of(work, "fix") == [["mace_tstat", "all", "nvt", "temp", "298.15", "298.15", "0.1"]]
    assert args_of(work, "unfix") == [["mace_tstat"]]


@pytest.mark.parametrize("drawn,s_l", [(0, 1), (899000000, 1), (899000001, 2)])
def test_seed_mapping_of_a_drawn_seed(lammps, tmp_path, monkeypatch, drawn, s_l):
    # G6 (CON-FIX-1 AL-4): s_L = 1 + (s mod 899000000): 0 -> 1, 899000000 -> 1, 899000001 -> 2
    import secrets
    monkeypatch.setattr(secrets, "randbelow", lambda n: drawn)
    work, _ = write(lammps, tmp_path, ec(), "MD")
    assert _md_seed(work) == s_l and sidecar(work)["lammps"]["seed_lammps"] == s_l


def test_user_seed(lammps, tmp_path):
    work, _ = write(lammps, tmp_path, ec(), "MD", {"md.seed": 899000000})
    assert _md_seed(work) == 1
    work = tmp_path / "rs6"
    reasons = refused(lambda: lammps.write_input(calc_for("MD", {"md.seed": 899000001}), work, structure=ec(),
                                                 job_name="job"))
    assert reasons == [caps.RS6]
    assert not work.exists() or not any(work.iterdir())


# --- 6. refusals before any file (B3) -----------------------------------------------------------------------------

def _empty(work):
    return not work.exists() or not any(work.iterdir())


def test_untyped_atoms_every_rt1(lammps, tmp_path):
    import dataclasses
    from mace.codes import base
    from mace.core.intent import Intent
    s = ec()
    bad = dataclasses.replace(s, numbers=tuple(104 if i in (2, 5) else z for i, z in enumerate(s.numbers)))
    work = tmp_path / "rt1"
    reasons = refused(lambda: lammps.write_input(calc_for("SP"), work, structure=bad, job_name="job"))
    assert reasons == [caps.rt1("UFF4MOF", 3, "Rf"), caps.rt1("UFF4MOF", 6, "Rf")]
    shown = base.offer("lammps", "SP", bad, Intent(method=descriptor("UFF4MOF")))
    assert shown.reason == reasons[0] and _empty(work)


@pytest.mark.parametrize("case", ["nve", "charged", "velocity", "minimizer", "box0d", "pressure2d", "thermostat"])
def test_refusals_before_files(lammps, tmp_path, case):
    work = tmp_path / case
    s, kind, values, md, want, raw = ec(), "MD", {}, None, None, {}
    if case == "nve":
        md, want = MDIntent(ensemble="nve"), caps.RL5
    elif case == "charged":
        import dataclasses
        s, want = dataclasses.replace(ec(), charge=1), caps.RL4
    elif case == "velocity":
        raw, want = {"md.velocity_init": "weird"}, "'md.velocity_init' must be one of maxwell-boltzmann, uniform"
    elif case == "minimizer":
        kind, raw, want = "OPT", {"min.algorithm": "fire"}, "'min.algorithm' must be one of cg, sd"
    elif case == "box0d":
        kind, values, want = "OPT", {"lammps.box_relax": True}, caps.RS4
    elif case == "pressure2d":
        s, kind, values, want = hbn(), "OPT", {"lammps.box_relax": True, "lammps.box_relax_pressure": 1.0}, caps.RS5
    elif case == "thermostat":
        raw = {"md.thermostat": "berendsen"}
        want = "'md.thermostat' must be one of langevin, nose-hoover"
    import dataclasses
    # UX-3: the three are lists; an unlisted value (a hand-edited plan) is refused by the writer's validate, before
    # RN1/RN2 and before any file
    calc = calc_for(kind, values, md=md)
    options = {k: v for k, v in calc.settings["options"].items() if k not in raw}
    calc = dataclasses.replace(calc, settings={**calc.settings, **raw, "options": options})
    reasons = refused(lambda: lammps.write_input(calc, work, structure=s, job_name="job"))
    assert want in reasons, reasons
    assert _empty(work)


def test_box_margin(lammps, tmp_path):
    # LC2: 0 (and below) refused by validate; 150 Å written with the note; on 3D recorded, not used
    sel = PartialSelection(code="lammps", calc_type="SP", extra=FF)
    specs = schema.specs_for(sel)
    assert caps.RS7 in [r.reason for r in schema.validate(specs, {"lammps.box_margin": 0.0}, sel)[1]]
    assert schema.validate(specs, {"lammps.box_margin": -1.0}, sel)[1]          # the spec's minimum 0 Å
    work, _ = write(lammps, tmp_path, ec(), values={"lammps.box_margin": 150.0})
    rec = sidecar(work)["lammps"]
    assert rec["box_margin_A"] == 150.0 and caps.W_MARGIN in rec["notes"]
    b = rec["box"]
    ec_s = ec()
    assert abs((b["xhi"] - b["xlo"]) - (max(p[0] for p in ec_s.positions) - min(p[0] for p in ec_s.positions)
                                       + 300.0)) < 1e-9
    work, _ = write(lammps, tmp_path, ec(), tag="default")
    rec = sidecar(work)
    # C4 default = C1 + 2 Å = 14.5 Å (B3), recorded with origin policy
    assert rec["lammps"]["box_margin_A"] == 14.5 and caps.W_MARGIN not in rec["lammps"]["notes"]
    assert rec["run"]["options"]["lammps.box_margin"]["value"] == 14.5
    assert rec["run"]["options"]["lammps.box_margin"]["origin"] == "policy"
    work, _ = write(lammps, tmp_path, diamond(), values={"lammps.box_margin": 20.0}, tag="bulk")
    assert caps.NOTE_MARGIN_3D in sidecar(work)["lammps"]["notes"]


def test_no_structure_is_refused(lammps, tmp_path):
    work = tmp_path / "none"
    assert refused(lambda: lammps.write_input(calc_for("SP"), work, structure=None, job_name="job")) == [caps.RS8]
    assert _empty(work)


# --- 7. the MD values come from settings (PLX-3) ------------------------------------------------------------------

def test_md_values_from_settings(lammps, tmp_path, seed777):
    _ase()
    calc = CalculationSpec(method=descriptor("UFF4MOF"), calc_type="MD", code="lammps",
                           md=MDIntent(temperature_k=300.0, steps=50),
                           settings=settings_for("MD", {"md.temperature": 310.0}))
    work = tmp_path / "md"
    lammps.write_input(calc, work, structure=ec(), job_name="job")
    assert args_of(work, "velocity")[0][2] == "310"
    assert args_of(work, "fix")[1][3:5] == ["310", "310"]
    assert args_of(work, "run")[0] == ["1000"]                 # md.steps from settings, not calc.md's 50
    md = sidecar(work)["run"]["md"]
    assert (md["temperature_k"], md["steps"], md["seed"], md["friction_per_fs"]) == (310.0, 1000, 777, 0.01)
    assert md["thermostat"] == "langevin"
    work, _ = write(lammps, tmp_path, ec(), "MD", {"md.thermostat": "nose-hoover"}, tag="nh")
    assert sidecar(work)["run"]["md"]["friction_per_fs"] is None


# --- 8. the LAMMPS-child recompute rule (LK37, LC9) ---------------------------------------------------------------

DERIVED = ("lammps.supercell", "lammps.box_margin", "lammps.maxeval", "lammps.min_dump_every",
           "lammps.supercell_stretch")


def _parent(origin):
    opts = {"lammps.vdw_cutoff": {"value": 10.0, "origin": "user", "note": ""},
            "min.max_steps": {"value": 800, "origin": "deviation", "note": ""}}
    for key, value in zip(DERIVED, ([3, 3, 3], 14.5, 5000, 10, 1.1)):
        opts[key] = {"value": value, "origin": origin, "note": ""}
    return opts


def test_parent_values_drop_derived_values(lammps, tmp_path):
    got = lw.parent_values(_parent("policy"))
    assert not set(DERIVED) & set(got)
    assert got["lammps.vdw_cutoff"] == 10.0 and got["min.max_steps"] == 800
    assert lw.supercell_ask(_parent("policy"), polyacetylene()) is None
    # the child derives them from its own structure: polyacetylene's rule, not the parent's 3 3 3
    calc = CalculationSpec(method=descriptor("UFF4MOF"), calc_type="SP", code="lammps",
                           settings=settings_for("SP", parent=got))
    work = tmp_path / "child"
    lammps.write_input(calc, work, structure=polyacetylene(), job_name="job")
    rec = sidecar(work)
    assert rec["lammps"]["supercell"] == formula_rule(polyacetylene())[0]
    assert rec["run"]["options"]["lammps.vdw_cutoff"] == {"value": 10.0, "origin": "parent",
                                                                      "note": rec["run"]["options"][
                                                                          "lammps.vdw_cutoff"]["note"]}


def test_user_set_parent_values_follow_and_ask(lammps):
    got = lw.parent_values(_parent("user"))
    assert got["lammps.supercell"] == [3, 3, 3] and got["lammps.box_margin"] == 14.5
    ask = lw.supercell_ask(_parent("user"), polyacetylene())
    assert isinstance(ask, Ask) and ask.id == "lammps_supercell"
    assert ask.question == ("The parent used a supercell you set (3 3 3); the child's structure is 27 copies "
                            "already. Use the rule for the child's structure, or keep your supercell?")
    assert (ask.choices, ask.default, ask.answered) == (("rule", "parent"), "rule", None)
    assert lw.supercell_ask(_parent("user"), polyacetylene(), answered="parent").answered == "parent"
    assert lw.parent_values(_parent("user"), supercell_from="parent")["lammps.supercell"] == [3, 3, 3]
    assert "lammps.supercell" not in lw.parent_values(_parent("user"), supercell_from="rule")


# --- 9. the registration (the real path) --------------------------------------------------------------------------

def test_get_in_a_fresh_child_loads_no_heavy_module():
    """PL-A's import budget through the permanent entry: no numpy, ase or mace.calculators."""
    code = ("import sys\nsys.path.insert(0, %r)\nfrom mace import codes\nb = codes.get('lammps')\nb.capabilities\n"
            "print(' '.join(sorted(sys.modules)))\n" % str(REPO_ROOT))
    proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(REPO_ROOT), env=minimal_env(),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = set(proc.stdout.split())
    heavy = sorted(m for m in loaded if m in ("numpy", "ase") or m.startswith(("numpy.", "ase.", "mace.calculators")))
    assert heavy == [] and "mace.codes.lammps.backend" in loaded


def test_recognition_through_the_registry(lammps, tmp_path):
    if "lammps" not in codes.names():
        pytest.skip("lammps is registered by PL-B's registration commit")
    lmp = sorted(GOLDEN.glob("*/job.lmp"))[0]
    assert codes.for_input(lmp).name == "lammps"
    d12 = sorted(SUITE.rglob("*.d12"))[0]
    got = codes.for_input(d12)
    assert got is None or got.name != "lammps"
    outs = sorted(SUITE.rglob("*.out"))
    corpus = REPO_ROOT / "test"
    if corpus.is_dir():
        outs += sorted(corpus.rglob("*.out"))[:20]
    assert outs
    for p in outs:
        with open(p, "rb") as fh:
            assert lammps.claims_output(p, fh.read(codes.HEAD_BYTES)) is False, p
