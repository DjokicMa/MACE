"""PL-D (W20): LAMMPS's UFF against ``mace calc``'s UFF on the same structures (LAMMPS.md LK18-LK21).

LAMMPS's side is PL-HP1's real outputs (``tests/data/lammps/``, run folders assembled by PL-C's rule,
``test_codes_lammps_read.assemble``) read through PL-C's ``read.facts``; MACE's side is ``UFFCalculator`` with the
run's own model and cutoff from its sidecar (decision 58) on the structure PL-B's writer was given
(``test_codes_lammps_write``'s factories). Compared: the five terms and ``pe`` per input cell, the force on every
written atom, the 3D pressure tensor, three thermal geometries, the improper sign at a pyramidal group-15 center
and ``mace_cli calc sp``.

Two constants differ and are matched here, never in the product:
* kcal/mol: the writer's kappa is MACE's exact CODATA-2018 value (LK18, D18); ``uff.py`` converts with
  ``ase.units`` (CODATA 2014). Every reference energy, force and stress is multiplied by
  ``ratio = write.KCAL_MOL_TO_EV / uff._kcal()`` (LK20's kappa row).
* the pressure unit: LAMMPS's metal ``force->nktv2p = 1.6021765e6`` bar per eV/Å³
  (``src/update.cpp:193@stable_2Aug2023_update2``), 8.36e-8 below CODATA 2018; the reference stress is converted
  with it, never ``ase.units.GPa``.

LK21's bounds (PL-D settles them; brief §1.2), one per quantity, after the ratio:
* energies, per term and ``pe``, per input cell: |dE| <= 1e-11 eV + 1e-12 |E_ref|;
* forces, per component, every written atom: |dF| <= 1e-10 eV/Å;
* 3D pressure tensor, per component in the input frame: |dP| <= 1e-10 GPa + 1e-12 max|P_ref|.
Measured worst cases (PL-D brief's evidence table): 7.66e-14 eV (diamond ``evdwl``), 6.70e-12 eV/Å (hBN, LAMMPS's
own cancellation noise on near-zero forces), 1.85e-12 GPa (diamond).

V2: every expected number below cites a fixture line (file:line), a LAMMPS source line, a CODATA value or a hand
calculation.
"""
import json
import math
import subprocess
import sys

import pytest

pytest.importorskip("numpy", reason="the UFF reference (mace/calculators/uff.py) needs numpy")
pytest.importorskip("ase", reason="the UFF reference types structures with ASE (LK8, LK19)")

import numpy as np  # noqa: E402

from helpers import REPO_ROOT, mace_env  # noqa: E402
from mace.calculators import uff  # noqa: E402
from mace.codes.lammps import classify, read  # noqa: E402
from mace.codes.lammps import uff_types  # noqa: E402
from mace.codes.lammps import write as lw  # noqa: E402
from mace.core.structure import Structure  # noqa: E402
from test_codes_lammps_read import DATA, GOLDEN, assemble  # noqa: E402
from test_codes_lammps_write import diamond, ec, hbn, ph3, polyacetylene, sod  # noqa: E402

#: LAMMPS metal units: ``force->nktv2p = 1.6021765e6;`` (src/update.cpp:193@stable_2Aug2023_update2)
NKTV2P = 1.6021765e6
#: bar -> GPa, exact (1 bar = 1e5 Pa)
BAR_TO_GPA = 1e-4
FORCE_TOL = 1e-10
#: PH₃ 85°: forces against ratio · F_uff − ∇gap, the gradient by central differences (h = 1e-5 Å): the difference
#: quotient's truncation (h² f''' / 6) and rounding (1e-16 · E / h) errors stay near 1e-10 (measured 1.55e-10)
FD_STEP = 1e-5
FD_TOL = 1e-8
#: mace calc's ``report.energy_parts_eV`` is rounded to 6 decimals (uff.py ``UFFBackend.report``)
ROUNDED = 5e-7
#: ``#define SMALL 0.001`` (src/EXTRA-MOLECULE/improper_fourier.cpp@stable_2Aug2023_update2)
FOURIER_SMALL = 0.001
#: a number LAMMPS or the writer printed with %.15g, read back: within half a unit of the 15th digit
PRINTED = 1e-12
#: thermo keyword -> ``UFFCalculator.parts`` name (LK21; ``read.TERMS`` is the same mapping)
TERMS = (("ebond", "bond"), ("eangle", "angle"), ("edihed", "torsion"), ("eimp", "inversion"), ("evdwl", "vdw"))
NAMES = [name for _, name in TERMS]

#: MANIFEST row -> (factory, golden of the sidecar). Final thermo rows (V2), M from the sidecar ``multiplicity``:
#: h2-EC-sp/job.log:98 (M 1), h1-EC-sp-kk/job.log:101 (M 1), h2-diamond-sp/job.log:73 (M 125),
#: h2-polyacetylene-sp/job.log:85 (M 4), h2-SOD-sp/job.log:75 (M 8), h2-ph3-93p5/job.log:73 and
#: h2-ph3-85/job.log:73 (M 1); hBN: h3-hBN-opt/job.log:86, the minimize block's step 0 (M 25)
CASES = {
    "h2-EC-sp": ec, "h1-EC-sp-kk": ec, "h2-diamond-sp": diamond, "h3-hBN-opt": hbn,
    "h2-polyacetylene-sp": polyacetylene, "h2-SOD-sp": sod, "h2-ph3-93p5": lambda: ph3(93.5),
    "h2-ph3-85": lambda: ph3(85.0),
}
MULTIPLICITY = {"h2-EC-sp": 1, "h1-EC-sp-kk": 1, "h2-diamond-sp": 125, "h3-hBN-opt": 25,
                "h2-polyacetylene-sp": 4, "h2-SOD-sp": 8, "h2-ph3-93p5": 1, "h2-ph3-85": 1}
FORCE_CASES = {"h2-EC-sp": ec, "h2-diamond-sp": diamond, "h2-hBN-sp": hbn, "h2-polyacetylene-sp": polyacetylene,
               "h2-SOD-sp": sod, "h2-ph3-93p5": lambda: ph3(93.5)}
THERMAL = ("h5-EC-md-finalsp", "h5-hBN-md-finalsp", "h5-polyacetylene-md-finalsp")
#: tests/test_codes_lammps_classify.py ``EXPECTED`` (re-derived at the base): COMPLETED and MIN_CONVERGED
EXPECTED_CLASS = {"h2-EC-sp": ("completed", "COMPLETED"), "h1-EC-sp-kk": ("completed", "COMPLETED"),
                  "h2-diamond-sp": ("completed", "COMPLETED"), "h2-polyacetylene-sp": ("completed", "COMPLETED"),
                  "h2-SOD-sp": ("completed", "COMPLETED"), "h2-ph3-85": ("completed", "COMPLETED"),
                  "h2-ph3-93p5": ("completed", "COMPLETED"), "h5-EC-md-finalsp": ("completed", "COMPLETED"),
                  "h3-hBN-opt": ("completed", "MIN_CONVERGED")}


def ratio() -> float:
    """kappa_MACE / kappa_ASE (LK20's kappa row: the test multiplies UFF parts by kappa / kappa_ASE)."""
    return lw.KCAL_MOL_TO_EV / uff._kcal()


def e_tol(ref: float) -> float:
    return 1e-11 + 1e-12 * abs(ref)


def p_tol(P_ref) -> float:
    return 1e-10 + 1e-12 * float(np.max(np.abs(P_ref)))


# --- the two sides -----------------------------------------------------------------------------------------------

def folder(rid, tmp_path):
    return assemble(rid, tmp_path / rid)


def sidecar(out):
    return json.loads((out.parent / "job.mace.json").read_text(encoding="utf-8"))


def calculator(record):
    """The run's own model and cutoff (decision 58), and its switch width equal to uff.py's."""
    opts = record["run"]["options"]
    assert opts["lammps.vdw_switch_width"]["value"] == uff.SWITCH_WIDTH
    return uff.UFFCalculator(mode=record["lammps"]["mode"], cutoff=float(opts["lammps.vdw_cutoff"]["value"]))


def reference(structure, record):
    """(atoms, calculator) after one evaluation; a ``Structure`` becomes the atoms the writer typed
    (``atoms_for_typing``), ``ase.Atoms`` are used as given."""
    atoms = uff_types.atoms_for_typing(structure) if isinstance(structure, Structure) else structure
    calc = calculator(record)
    atoms.calc = calc
    atoms.get_potential_energy()
    return atoms, calc


def first_row(out):
    """hBN's LAMMPS side: the first row of the minimize block (step 0, the input geometry), by column name."""
    block = read.Run(out).blocks(0)[0]
    assert block["rows"][0][list(block["columns"]).index("step")] == 0
    return dict(zip(block["columns"], block["rows"][0]))


def lammps_energies(rid, out):
    """(per term, pe), per input cell."""
    if rid == "h3-hBN-opt":
        row, M = first_row(out), sidecar(out)["lammps"]["multiplicity"]
        return {name: row[kw] / M for kw, name in TERMS}, row["pe"] / M
    f = read.facts(out)
    return f.raw["per_term_ev"], f.energy_ev


def dump_system(path):
    """A dump frame as the whole simulated system in LAMMPS's frame, as given (no centering, no rotation):
    (ase.Atoms, forces by id, types by id)."""
    text = path.read_text(encoding="utf-8")
    bounds = [ln for ln in text.splitlines() if ln.startswith("ITEM: BOX BOUNDS")][-1].split()[-3:]
    fr = read.dump_frames(text)[-1]
    b = fr["box"]
    # doc Howto_triclinic: a = (lx, 0, 0), b = (xy, ly, 0), c = (xz, yz, lz)
    rows = [[b["xhi"] - b["xlo"], 0.0, 0.0], [b["xy"], b["yhi"] - b["ylo"], 0.0],
            [b["xz"], b["yz"], b["zhi"] - b["zlo"]]]
    pbc = tuple(s == "pp" for s in bounds)
    import ase
    ids = sorted(fr["atoms"])
    atoms = [fr["atoms"][i] for i in ids]
    system = ase.Atoms(symbols=[a["element"] for a in atoms], positions=[[float(a[c]) for c in "xyz"] for a in atoms],
                       cell=rows, pbc=pbc)
    forces = np.array([[float(a[c]) for c in ("fx", "fy", "fz")] for a in atoms])
    return system, forces, [str(a["type"]) for a in atoms]


def lammps_bonds(folder_):
    """The bonds LAMMPS ran (``job.data`` Bonds, ``job.lmp`` ``bond_coeff t K r0``): sorted ((i, j), r0), 0-based."""
    r0 = {w[1]: float(w[3]) for w in (ln.split() for ln in (folder_ / "job.lmp").read_text(encoding="utf-8")
                                       .splitlines()) if w[:1] == ["bond_coeff"]}
    lines = (folder_ / "job.data").read_text(encoding="utf-8").splitlines()
    i = lines.index("Bonds") + 1
    while not lines[i].strip():
        i += 1
    out = []
    while i < len(lines) and lines[i].strip():
        _, t, a, b = lines[i].split()[:4]
        out.append(((min(int(a), int(b)) - 1, max(int(a), int(b)) - 1), r0[t]))
        i += 1
    return sorted(out)


# --- (1) kappa --------------------------------------------------------------------------------------------------

def test_kappa_is_codata_2018_and_the_ratio_is_recorded(record_property):
    # LK18: 4184 J per thermochemical kcal / (N_A = 6.02214076e23 mol^-1 * e = 1.602176634e-19 C), both exact SI
    # values: 0.0433641042418009 eV
    hand = 4184 / (6.02214076e23 * 1.602176634e-19)
    assert abs(lw.KCAL_MOL_TO_EV - hand) <= 1e-15 * hand
    assert abs(hand - 0.0433641042418009) <= 1e-15
    r = lw.KCAL_MOL_TO_EV / uff._kcal()
    record_property("kappa_ratio_minus_1", r - 1)     # 7.868437e-9 with ASE 3.25 (PL_HP1_REPORT.md §3)
    print("kappa ratio - 1 = %.6e" % (r - 1))


# --- (2) per term and pe, per input cell --------------------------------------------------------------------------

@pytest.mark.parametrize("rid", list(CASES))
def test_energies_per_term_and_pe(tmp_path, rid):
    out = folder(rid, tmp_path)
    record = sidecar(out)
    assert record["lammps"]["multiplicity"] == MULTIPLICITY[rid]
    _, calc = reference(CASES[rid](), record)
    k = ratio()
    terms, pe = lammps_energies(rid, out)
    assert set(terms) == set(NAMES)
    for name in NAMES:
        if rid == "h2-ph3-85" and name == "inversion":
            continue                                     # the sign rule's case (6)
        ref = k * calc.parts.get(name, 0.0)
        assert abs(terms[name] - ref) <= e_tol(ref), (rid, name, terms[name], ref)
    if rid != "h2-ph3-85":
        ref = k * calc.results["energy"]
        assert abs(pe - ref) <= e_tol(ref), (rid, pe, ref)


# --- (3) forces on every written atom -------------------------------------------------------------------------

@pytest.mark.parametrize("rid", list(FORCE_CASES))
def test_forces_on_every_written_atom(tmp_path, rid):
    out = folder(rid, tmp_path)
    record = sidecar(out)
    atoms, calc = reference(FORCE_CASES[rid](), record)
    ref = ratio() * calc.results["forces"]
    N, M = len(atoms), record["lammps"]["multiplicity"]
    # LK14: copy c of input atom i has id c*N + i + 1; f_input = Rᵀ · f_L (LK10), read.Frame.forces
    got = np.array(read.Run(out).final_forces())
    assert got.shape == (M * N, 3)
    expect = np.tile(ref, (M, 1))
    assert float(np.max(np.abs(got - expect))) <= FORCE_TOL, rid
    if (out.parent / "job.log").exists():               # PL-C's per-input-atom means (W19, brief §1.4)
        mean = np.array(read.facts(out).raw["forces_ev_per_a"])
        assert float(np.max(np.abs(mean - ref))) <= FORCE_TOL, rid


# --- (4) 3D pressure ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rid,factory", [("h2-diamond-sp", diamond), ("h2-SOD-sp", sod)])
def test_pressure_tensor_3d(tmp_path, rid, factory):
    # h2-diamond-sp/job.log:73 press 256040.400203689 bar = 25.6040400203689 GPa: bound 1e-10 + 1e-12 * 25.6 =
    # 1.256e-10 GPa; h2-SOD-sp/job.log:75 press -50247.384936848 bar = -5.0247 GPa: bound 1.050e-10 GPa
    out = folder(rid, tmp_path)
    record = sidecar(out)
    _, calc = reference(factory(), record)
    s = calc.results["stress"]                          # Voigt xx yy zz yz xz xy, eV/Å³
    sigma = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    P_ref = -sigma * ratio() * NKTV2P * BAR_TO_GPA      # GPa, the input frame
    raw = read.facts(out).raw
    tol = p_tol(P_ref)
    assert float(np.max(np.abs(np.array(raw["stress_gpa"]) - P_ref))) <= tol, rid
    assert abs(raw["pressure_gpa"] - float(np.trace(P_ref)) / 3) <= tol, rid
    if rid == "h2-diamond-sp":
        assert abs(raw["pressure_gpa"] - 25.6040400203689) <= PRINTED


# --- (5) thermal geometries (the SP on each MD's final structure) ----------------------------------------------

@pytest.mark.parametrize("rid", THERMAL)
def test_thermal_geometry(tmp_path, rid):
    out = folder(rid, tmp_path)
    record = sidecar(out)
    s, f_lammps, types = dump_system(out.parent / "job_final.lammpstrj")
    atoms, calc = reference(s, record)
    uff_of = {str(t["type"]): t["uff_type"] for t in record["lammps"]["type_map"]}
    assert list(calc.topology.types) == [uff_of[t] for t in types], rid     # else a stop, not a skip (brief §1.7)
    # and the bond orders: UFF typing at a thermal geometry may pick the other Kekulé structure of a conjugated
    # chain, while LAMMPS keeps the writer's bonds (the rest lengths r0 carry the order)
    ours = sorted(((min(i, j), max(i, j)), float(calc.terms.b_r0[n]))
                  for n, (i, j, _, _) in enumerate(calc.topology.bonds))
    theirs = lammps_bonds(out.parent)
    assert [b for b, _ in ours] == [b for b, _ in theirs], rid
    assert max(abs(x - y) for (_, x), (_, y) in zip(ours, theirs)) <= PRINTED, rid
    k = ratio()
    assert float(np.max(np.abs(f_lammps - k * calc.results["forces"]))) <= FORCE_TOL, rid
    if rid == "h5-EC-md-finalsp":
        # h5-EC-md-finalsp/job.log:100 (M 1): pe 1.17962442770977, eimp 0.0197236436745095
        f = read.facts(out)
        assert abs(f.raw["per_term_ev"]["inversion"] - 0.0197236436745095) <= 1e-15
        for name in NAMES:
            ref = k * calc.parts.get(name, 0.0)
            assert abs(f.raw["per_term_ev"][name] - ref) <= e_tol(ref), name
        ref = k * calc.results["energy"]
        assert abs(f.energy_ev - ref) <= e_tol(ref)


# --- (6) the improper sign at a pyramidal group-15 center (LK20's settled limit) -----------------------------

def _fourier_coeffs(lmp_text):
    """``improper_coeff 1 K C0 C1 C2 all`` of the run's own input."""
    words = [ln.split() for ln in lmp_text.splitlines() if ln.split()[:1] == ["improper_coeff"]]
    assert len(words) == 1
    K, C0, C1, C2, all_ = (float(x) for x in words[0][2:7])
    assert all_ == 1
    return K, C0, C1, C2


def _impropers(data_text):
    """The ``Impropers`` section's atoms (0-based)."""
    lines = data_text.splitlines()
    i = lines.index("Impropers") + 1
    while not lines[i].strip():
        i += 1
    out = []
    while i < len(lines) and lines[i].strip():
        out.append(tuple(int(x) - 1 for x in lines[i].split()[2:6]))
        i += 1
    return out


def fourier_eimp(P, impropers, coeffs):
    """improper_fourier.cpp's energy (``compute``: ``addone`` for the listed order and, with ``all``, the two
    rotations i1,i4,i2,i3 and i1,i3,i4,i2; ``addone``: c = (vb1 × vb2)^ · vb3^, s = sqrt(1 - c²) at least SMALL,
    s negated when projhfg = vb3·vb1^ + vb3·vb2^ > 0, E = K (C0 + C1 s + C2 (2 s² - 1))); (energy, flips, calls)."""
    K, C0, C1, C2 = coeffs
    e, flips, calls = 0.0, 0, 0
    for (i1, i2, i3, i4) in impropers:
        for (a, b, c) in ((i2, i3, i4), (i4, i2, i3), (i3, i4, i2)):
            vb1, vb2, vb3 = P[a] - P[i1], P[b] - P[i1], P[c] - P[i1]
            ax = np.cross(vb1, vb2)
            ra, rh = max(np.linalg.norm(ax), FOURIER_SMALL), max(np.linalg.norm(vb3), FOURIER_SMALL)
            cc = min(1.0, max(-1.0, float(ax @ vb3) / (ra * rh)))
            s = max(math.sqrt(1.0 - cc * cc), FOURIER_SMALL)
            projhfg = float(vb3 @ vb1) / np.linalg.norm(vb1) + float(vb3 @ vb2) / np.linalg.norm(vb2)
            if projhfg > 0.0:
                s = -s
                flips += 1
            calls += 1
            e += K * (C0 + C1 * s + C2 * (2.0 * s * s - 1.0))
    return e, flips, calls


def test_improper_sign_rule_reproduces_lammps(tmp_path):
    k = ratio()
    seen = {}
    for rid, angle, eimp in (("h2-ph3-85", 85.0, -1.78375169410326),        # h2-ph3-85/job.log:73
                             ("h2-ph3-93p5", 93.5, -1.8720009118766)):      # h2-ph3-93p5/job.log:73
        out = folder(rid, tmp_path)
        record = sidecar(out)
        flags = json.loads(record["run"].get("flags_json") or "{}")
        assert bool(flags.get("improper_sign_mismatch")) is (rid == "h2-ph3-85"), rid
        structure = ph3(angle)
        atoms, calc = reference(structure, record)
        P0 = np.array(structure.positions, float)
        fr = read.Frame(record)
        d = read.read_data_file((out.parent / "job.data").read_text(encoding="utf-8"))
        assert float(np.max(np.abs(np.array(fr.positions(d["atoms"], d["box"])) - P0))) <= PRINTED
        coeffs = _fourier_coeffs((out.parent / "job.lmp").read_text(encoding="utf-8"))
        imps = _impropers((out.parent / "job.data").read_text(encoding="utf-8"))
        e_rule, flips, calls = fourier_eimp(P0, imps, coeffs)
        assert calls == 3
        f = read.facts(out)
        assert abs(f.raw["per_term_ev"]["inversion"] - eimp) <= 1e-15
        assert abs(e_rule - eimp) <= e_tol(eimp), (rid, e_rule, eimp)
        inv = k * calc.parts["inversion"]
        rest = k * calc.results["energy"] - inv
        assert abs(f.energy_ev - (rest + e_rule)) <= e_tol(rest + e_rule), rid
        seen[rid] = (flips, eimp - inv)
        if rid == "h2-ph3-93p5":
            assert abs(eimp - inv) <= e_tol(inv)
            continue
        # LAMMPS's force = ratio · F_uff − ∇gap, gap = E_rule − ratio · E_inversion,uff (central differences)
        f_lammps = np.array(read.Run(out).final_forces())

        def gap(P):
            atoms.positions = P
            atoms.get_potential_energy()
            return fourier_eimp(P, imps, coeffs)[0] - k * calc.parts["inversion"]

        grad = np.zeros_like(P0)
        for i in range(len(P0)):
            for c in range(3):
                Pp, Pm = P0.copy(), P0.copy()
                Pp[i, c] += FD_STEP
                Pm[i, c] -= FD_STEP
                grad[i, c] = (gap(Pp) - gap(Pm)) / (2 * FD_STEP)
        atoms.positions = P0
        atoms.get_potential_energy()
        F_uff = k * calc.results["forces"]
        assert float(np.max(np.abs(f_lammps - (F_uff - grad)))) <= FD_TOL
        assert float(np.max(np.abs(f_lammps - F_uff))) > 0.1       # 0.775 eV/Å: the case keeps its meaning
    assert seen["h2-ph3-85"][0] == 3 and seen["h2-ph3-93p5"][0] == 0
    # PL_HP1_REPORT.md §3: eimp_LAMMPS − ratio · inversion_uff = +8.751e-2 eV at 85° (four significant digits)
    assert abs(seen["h2-ph3-85"][1] - 8.751e-2) <= 5e-6


# --- (7) the small-angle penalty, (8) the compared terms ------------------------------------------------------

def _all_references(tmp_path):
    for rid, factory in list(CASES.items()) + [("h2-hBN-sp", hbn)]:
        if rid in ("h1-EC-sp-kk", "h3-hBN-opt"):
            continue
        out = folder(rid, tmp_path)
        yield (rid,) + reference(factory(), sidecar(out))
    for rid in THERMAL:
        out = folder(rid, tmp_path)
        yield (rid,) + reference(dump_system(out.parent / "job_final.lammpstrj")[0], sidecar(out))


def test_no_angle_reaches_the_small_angle_penalty(tmp_path):
    # uff.py adds exp(-20 (theta - theta0 + 0.25)) for n >= 1 angles with cos theta > ANGLE_CORRECTION (0.8660,
    # 30°); LAMMPS has no such term. Measured smallest n >= 1 angles: EC 109.56°, hBN 120.00°, polyacetylene
    # 118.54°; diamond, SOD and PH₃ have none
    for rid, atoms, calc in _all_references(tmp_path):
        t = calc.terms
        n1 = t.a_order > 0
        if not n1.any():
            continue
        pos, cell = atoms.positions, atoms.cell.array
        Pb = pos[t.a_b[n1]]
        Pa = pos[t.a_a[n1]] + t.a_sa[n1] @ cell
        Pc = pos[t.a_c[n1]] + t.a_sc[n1] @ cell
        u, w = Pa - Pb, Pc - Pb
        cos = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
        assert float(cos.max()) <= uff.ANGLE_CORRECTION, rid


def test_parts_hold_only_the_five_compared_terms(tmp_path):
    # LK19 "charges": zero charges, so no coulomb part
    for rid, _, calc in _all_references(tmp_path):
        assert set(calc.parts) <= set(NAMES), (rid, sorted(calc.parts))


# --- (9) preconditions ----------------------------------------------------------------------------------------

def test_preconditions(tmp_path):
    for rid, expected in EXPECTED_CLASS.items():
        out = folder(rid, tmp_path)
        assert classify.classify(out) == expected, rid
    for rid, factory in list(CASES.items()) + list(FORCE_CASES.items()):
        out = folder(rid, tmp_path / "n")
        lk = sidecar(out)["lammps"]
        assert lk["n_input_atoms"] == len(factory().numbers), rid
        data = (out.parent / "job.data").read_text(encoding="utf-8")
        count = next(int(ln.split()[0]) for ln in data.splitlines() if ln.split()[1:] == ["atoms"])
        assert count == lk["multiplicity"] * lk["n_input_atoms"], rid
    # hBN's energies come from h3-hBN-opt's step 0: the two goldens' Atoms and topology sections are byte-equal,
    # and so are their coefficient lines
    sp, opt = ((GOLDEN / g / "job.data").read_bytes() for g in ("hBN-sp", "hBN-opt"))
    assert sp[sp.index(b"\nAtoms"):] == opt[opt.index(b"\nAtoms"):]

    def coeffs(g):
        return [ln for ln in (GOLDEN / g / "job.lmp").read_text(encoding="utf-8").splitlines()
                if ln.split()[:1] and ln.split()[0].startswith(("pair_", "bond_", "angle_", "dihedral_",
                                                                         "improper_", "special_bonds"))]
    assert coeffs("hBN-sp") == coeffs("hBN-opt")
    assert (DATA / "h3-hBN-opt" / "job.log").read_text(encoding="utf-8").splitlines()[0] == \
        "LAMMPS (2 Aug 2023 - Update 2)"


# --- (10) through mace_cli ------------------------------------------------------------------------------------

def test_mace_calc_sp_matches_lammps_pe(tmp_path):
    from ase.io import write
    out = folder("h2-EC-sp", tmp_path / "f")
    record = sidecar(out)
    xyz = tmp_path / "EC.xyz"
    write(str(xyz), ec().to_ase(), format="xyz")       # %22.15f positions (ase.io.xyz)
    site = tmp_path / "site.toml"
    site.write_text("", encoding="utf-8")
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "calc", "sp", str(xyz),
                        "-b", "uff", "-m", record["lammps"]["mode"], "--cutoff",
                        str(record["run"]["options"]["lammps.vdw_cutoff"]["value"]), "--json", "--force"],
                       cwd=str(tmp_path), env=mace_env(tmp_path, MACE_SITE_CONFIG=str(site)), capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout)
    k = ratio()
    pe = 1.31018881534069                                # h2-EC-sp/job.log:98, M 1
    assert abs(d["energy_eV"] * k - pe) <= e_tol(pe)
    row = dict(zip(("ebond", "eangle", "edihed", "eimp", "evdwl"),
                   (0.224699437834579, 0.875163685107142, 0.217781220968892, 3.62782712921996e-09,
                    -0.00745553219775184)))             # h2-EC-sp/job.log:98
    parts = d["report"]["energy_parts_eV"]
    for kw, name in TERMS:
        assert abs(parts.get(name, 0.0) * k - row[kw]) <= ROUNDED + e_tol(row[kw]), name


# --- (11) the bounds resolve the kappa gap --------------------------------------------------------------------

def test_bounds_see_the_unscaled_kappa_gap(tmp_path):
    if ratio() == 1.0:
        pytest.skip("ASE's kcal/mol equals MACE's: no kappa gap to resolve")
    out = folder("h2-EC-sp", tmp_path)
    _, calc = reference(ec(), sidecar(out))
    terms, _ = lammps_energies("h2-EC-sp", out)
    # EC eangle without the ratio: 0.875 eV * 7.87e-9 = 6.89e-9 eV against a 1.09e-11 eV bound
    over = [name for name in NAMES if abs(terms[name] - calc.parts.get(name, 0.0)) > e_tol(terms[name])]
    assert "angle" in over, over
