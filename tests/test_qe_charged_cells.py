"""Charged Quantum ESPRESSO cells on every dimensionality: charged molecules (0D) and Makov-Payne on a charged
simple-cubic 3D cell.

Rulings (Marcus Djokic, 2026-11-14): "4 a", option (a) of the charged-cell question, "charged 0D under MT, plus
Makov-Payne offered on charged cubic 3D cells"; "i htink a is best?", its recommended option, "charged simple-cubic 3D
cells stay allowed in QE; MACE stores and shows the uncorrected total; pw.x's Makov-Payne lines are kept as notes
only, never as a corrected energy"; and "we should support whatever QE actually supports", so a charged molecule is
written under 'none' and '2D' too.

pw.x 7.4.1 (V2, its own sources at tag qe-7.4.1): Martyna-Tuckerman is a "correction to both total energy and scf
potential" (INPUT_PW assume_isolated), so an isolated ion needs no compensating background; Makov-Payne is "ONLY FOR
CUBIC SYSTEMS" and with ``ibrav=0`` pw.x reads the lattice itself through ``at2ibrav`` (``PW/src/input.f90:1698-1703``,
``Modules/latgen.f90:490-625``), stopping unless it gives 1-3; its first-order term ``- madelung(ibrav_mp) / alat *
qq**2 / 2 * e2`` (``Modules/makov_payne.f90:193``) has no dielectric constant and its Madelung constants (``:123``)
assume L = Ω^(1/3), which is ``alat`` only for a simple-cubic cell. The ``at2ibrav`` values of test 12 are read from
``latgen.f90:501-553`` (the a = b = c branch), never from MACE's port. A charged slab or chain stays refused: pw.x has
no 1D Coulomb truncation (``input.f90:1339-1365``) and a slab's counter-charge (ESM electrodes, the gate) is a choice
of the study.

Every case through ``mace convert`` runs ``mace_cli`` as a subprocess with ``cwd=`` set and an isolated site file
(``tests/test_cli_code_qe.py``'s child); the structures are built here with ASE (skipped without it, as their
siblings are). Electron counts (PseudoDojo NC SR PBE v0.4.1 z_valence: N 5, H 1, Mg 10, O 6, Na 9): NH₄⁺ 5 + 4 − 1 =
8; the MgO supercell with one O removed 32 × 10 + 31 × 6 − 2 = 504.
"""
import math
import shutil

import pytest

from mace import codes
from mace.codes import base, schema
from mace.codes.qe import capabilities as caps
from mace.codes.qe import read
from mace.codes.qe import schema as qs
from mace.codes.qe import write
from mace.core.intent import Intent
from mace.core.methods import MethodDescriptor
from mace.core.refusal import Refusal
from mace.core.selection import OfferContext, PartialSelection

import qe_cells as cells
from test_cli_code_qe import HBN_CIF, PA_CIF, _ase, child_env, mace, read_back, sidecar_of, written
from test_codes_qe_read import stage
from test_codes_qe_write import pwi_keys

PBE = ("--method-functional", "PBE", "--method-dispersion", "none")
#: NH₄⁺ (Td): N-H 1.03 Å along the four body diagonals of a cube
NH = 1.03
#: MgO rock salt (Å): the conventional cube the 2 × 2 × 2 supercell repeats
MGO_A = 4.212


def _work(tmp_path, name="w"):
    work = tmp_path / name
    work.mkdir()
    return work


def convert(tmp_path, work, *args):
    """``mace convert --code qe --batch`` in ``work`` (it reads the CIF with ASE)."""
    _ase()
    return mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", *args, cwd=work)


def _cif(atoms, path):
    from ase.io import write as ase_write
    atoms.pbc = True
    ase_write(str(path), atoms, format="cif")
    return path


def nh4_cif(folder):
    """NH₄⁺ in a 10 Å box (ASE ``center(vacuum=10.0)``, P1), ``NH4.cif``."""
    _ase()
    from ase import Atoms
    d = NH / math.sqrt(3.0)
    atoms = Atoms("NH4", positions=[(0, 0, 0), (d, d, d), (d, -d, -d), (-d, d, -d), (-d, -d, d)])
    atoms.center(vacuum=10.0)
    return _cif(atoms, folder / "NH4.cif")


def mgo_vacancy_cif(folder, *, c_over_a=1.0, name="MgO_vO.cif"):
    """The MgO 2 × 2 × 2 conventional supercell with one O removed (63 atoms), its c axis scaled by ``c_over_a``."""
    _ase()
    from ase.build import bulk
    atoms = bulk("MgO", "rocksalt", a=MGO_A, cubic=True).repeat((2, 2, 2))
    del atoms[[a.index for a in atoms if a.symbol == "O"][0]]
    if c_over_a != 1.0:
        cell = atoms.get_cell()
        cell[2] = cell[2] * c_over_a
        atoms.set_cell(cell, scale_atoms=True)
    return _cif(atoms, folder / name)


def diamond_cif(folder):
    """Diamond's primitive (fcc) cell, ``diamond_p1.cif``."""
    _ase()
    return _cif(cells.diamond_primitive().to_ase(), folder / "diamond_p1.cif")


def bcc_cif(folder):
    """bcc sodium's primitive cell (one atom), ``Na_bcc.cif``."""
    _ase()
    from ase.build import bulk
    return _cif(bulk("Na", "bcc", a=4.23), folder / "Na_bcc.cif")


def pwi_of(work):
    (pwi,) = [p for p in written(work) if p.suffix == ".pwi"]
    return pwi_keys(pwi.read_text(encoding="utf-8"))


def notes_of(work):
    return sidecar_of(work)[1]["run"]["qe"]["notes"]


def lattice(keys):
    return [[float(x) for x in row.split()] for row in keys["CELL_PARAMETERS"]]


def _ok(proc):
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]


def _refused(proc, work, text):
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert text in proc.stderr, proc.stderr
    assert written(work) == []


def _intent(charge):
    return Intent(method=MethodDescriptor("dft", "PBE", rung="GGA", dispersion="D3BJ"), charge=charge)


# --- 11. a charged molecule: Martyna-Tuckerman by default, Makov-Payne, 'none' and '2D' written ---------------------

def test_a_charged_molecule_is_isolated_by_martyna_tuckerman(tmp_path):
    work = _work(tmp_path)
    nh4_cif(work)
    _ok(convert(tmp_path, work, "NH4.cif", "--dimensionality", "0", "--calc-type", "SP", "--net-charge", "1", *PBE))
    keys = pwi_of(work)
    assert keys["tot_charge"] == "1.0" and keys["assume_isolated"] == "'martyna-tuckerman'"
    assert keys["K_POINTS"] == ["1 1 1 0 0 0"]
    notes = notes_of(work)
    assert caps.N5_MT in notes and caps.N5 not in notes and caps.N5_IMAGES not in notes
    run = sidecar_of(work)[1]["run"]
    assert run["charge"] == 1 and run["qe"]["n_electrons"] == 8.0           # 5 + 4 − 1 (module docstring)


def test_a_charged_molecule_under_makov_payne_gets_its_cubic_box(tmp_path):
    work = _work(tmp_path)
    nh4_cif(work)
    _ok(convert(tmp_path, work, "NH4.cif", "--dimensionality", "0", "--calc-type", "SP", "--net-charge", "1",
                "--qe-assume-isolated", "makov-payne", *PBE))
    keys = pwi_of(work)
    assert keys["tot_charge"] == "1.0" and keys["assume_isolated"] == "'makov-payne'"
    lat = lattice(keys)
    assert lat[0][0] == lat[1][1] == lat[2][2] and qs._mp_lattice(lat) == 1
    notes = notes_of(work)
    assert caps.N1_MP.format(a=write._fmt_float(lat[0][0], ".6g")) in notes
    assert not {caps.N5, caps.N5_MT, caps.N5_IMAGES, caps.N_MP_3D} & set(notes)


@pytest.mark.parametrize("treatment,line", [("none", None), ("2D", "'2D'")])
def test_a_charged_molecule_without_a_correction_is_written_with_the_1_over_l_note(tmp_path, treatment, line):
    work = _work(tmp_path)
    nh4_cif(work)
    _ok(convert(tmp_path, work, "NH4.cif", "--dimensionality", "0", "--calc-type", "SP", "--net-charge", "1",
                "--qe-assume-isolated", treatment, *PBE))
    keys = pwi_of(work)
    assert keys["tot_charge"] == "1.0" and keys.get("assume_isolated") == line
    notes = notes_of(work)
    assert notes.index(caps.N5) + 1 == notes.index(caps.N5_IMAGES) and caps.N5_MT not in notes


def test_the_charged_0d_refusal_is_gone():
    assert not hasattr(caps, "R8_0D")
    assert not any("charged 0D" in text for text in caps.strings().values())
    assert caps.charged_cell(0) == (True, "")


def test_offer_and_the_field_views_take_a_charged_molecule(monkeypatch):
    import test_surface_parity as sp
    d = NH / math.sqrt(3.0)
    nh4 = cells.molecule((7, 1, 1, 1, 1), ((0, 0, 0), (d, d, d), (d, -d, -d), (-d, d, -d), (-d, -d, d)))
    assert not isinstance(base.offer("qe", "SP", nh4, _intent(1)), Refusal)
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    specs = schema.specs_for(sel)
    monkeypatch.setattr(sp, "CTX", OfferContext(include_hidden=True, structure=nh4))
    for name, view in {"gui": sp._gui_reasons, "cli": sp._cli_reasons, "mcp": sp._mcp_reasons}.items():
        assert view(specs, sel, "qe.tot_charge", 1.0) == [], name


# --- 12. _mp_lattice: pw.x's at2ibrav (a = b = c branch), no pw.x needed ---------------------------------------------

def _from_angles(alpha, beta, gamma):
    """Unit vectors with cos(b, c) = alpha, cos(a, c) = beta, cos(a, b) = gamma, a along x (a1(2) = 0)."""
    a1 = (1.0, 0.0, 0.0)
    a2 = (gamma, math.sqrt(1.0 - gamma * gamma), 0.0)
    cx = beta
    cy = (alpha - beta * gamma) / a2[1]
    return a1, a2, (cx, cy, math.sqrt(1.0 - cx * cx - cy * cy))


def _rotated_z(rows, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [(c * x - s * y, s * x + c * y, z) for x, y, z in rows]


def _trigonal_001(c):
    """pw.x's ibrav=5 vectors for cos(gamma) = ``c`` (latgen.f90's latgen: tx, ty, tz)."""
    tx, ty, tz = math.sqrt((1 - c) / 2), math.sqrt((1 - c) / 6), math.sqrt((1 + 2 * c) / 3)
    return [(tx, -ty, tz), (0.0, 2 * ty, tz), (-tx, -ty, tz)]


R = 1.5          # the body-centered tetragonal cell's c/a: cos(a1,a2) = cos(a1,a3) = R²/(2 + R²) ≠ cos(a2,a3)
BCT = [(0.5, -0.5, R / 2), (0.5, 0.5, R / 2), (-0.5, -0.5, R / 2)]   # pw.x's ibrav=7 vectors (latgen.f90)
#: (cell, at2ibrav's value by latgen.f90:501-553@qe-7.4.1; None = a cell whose sides differ, another branch)
AT2IBRAV = [
    ("simple cubic", [(4.0, 0, 0), (0, 4.0, 0), (0, 0, 4.0)], 1),
    ("fcc primitive", [(-0.5, 0, 0.5), (0, 0.5, 0.5), (-0.5, 0.5, 0)], 2),        # cos 1/2 (:519)
    ("bcc, all cosines -1/3", [(-0.5, 0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, -0.5)], -3),   # (:522)
    ("body-centered, Cartesian pair equal", BCT, 7),                              # (:535-538)
    ("body-centered, rotated about z", _rotated_z(BCT, 0.3), 3),                   # (:539-541)
    ("equal sides, cosines (0.3, 0.1, 0.1)", list(_from_angles(0.3, 0.1, 0.1)), 3),  # cosab = cosac ≠ cosbc, a1(2) = 0
    ("bcc (c, -c, c), c = 1/3", [(0.5, 0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, -0.5, 0.5)], 3),   # pw.x ibrav=3 (:544-547)
    ("trigonal, 001 axis", _trigonal_001(0.2), 5),                               # pw.x's ibrav=5 vectors (latgen)
    ("trigonal, 111 axis", list(_from_angles(0.2, 0.2, 0.2)), -5),               # (:525-531)
    ("equal sides, three cosines, |a1(1)| = |a2(1)|", [(0.6, 0.8, 0), (0.6, 0, 0.8), (0, 0.6, 0.8)], 11),
    ("tetragonal c/a 1.01", [(1, 0, 0), (0, 1, 0), (0, 0, 1.01)], None),
    ("cubic, one side 2e-5 alat longer", [(1, 0, 0), (0, 1, 0), (0, 0, 1 + 2e-5)], None),
    ("cubic, one side 0.5e-5 alat longer", [(1, 0, 0), (0, 1, 0), (0, 0, 1 + 0.5e-5)], 1),
]


@pytest.mark.parametrize("name,rows,want", AT2IBRAV, ids=[c[0] for c in AT2IBRAV])
def test_mp_lattice_is_pw_x_s_at2ibrav(name, rows, want):
    assert qs._mp_lattice(rows) == want


def test_mp_lattice_triclinic_default():
    # equal sides, three different cosines, not cosab = -cosac, |a1(1)| ≠ |a2(1)|: the triclinic default 14 (:510; the
    # table's "|a1(1)| = |a2(1)|" case gives 11, whose a2(2) test compares a2(2) with itself, :548-549)
    assert qs._mp_lattice(list(_from_angles(0.25, 0.05, 0.4))) == 14               # a1(1) = 1, a2(1) = 0.4


def test_only_simple_cubic_takes_makov_payne_on_3d():
    for name, rows, want in AT2IBRAV:
        got = qs._mp_lattice(rows)
        text = caps.R34_LATTICE.format(got=caps.MP_UNEQUAL if got is None else caps.MP_IBRAV.format(n=got))
        assert base.lint_reason(text) == [], name
        assert (got == 1) is (want == 1), name


# --- 13. Makov-Payne on a charged simple-cubic 3D cell (the uncorrected total stored) --------------------------------

def test_a_charged_cubic_vacancy_supercell_takes_makov_payne(tmp_path):
    work = _work(tmp_path)
    mgo_vacancy_cif(work)
    _ok(convert(tmp_path, work, "MgO_vO.cif", "--calc-type", "SP", "--net-charge", "2", "--qe-assume-isolated",
                "makov-payne", *PBE))
    keys = pwi_of(work)
    assert keys["tot_charge"] == "2.0" and keys["assume_isolated"] == "'makov-payne'" and keys["nat"] == "63"
    lat = lattice(keys)
    assert qs._mp_lattice(lat) == 1 and lat[0][0] == pytest.approx(2 * MGO_A, abs=1e-6)
    notes = notes_of(work)
    assert notes.index(caps.N5) + 1 == notes.index(caps.N_MP_3D)
    assert sidecar_of(work)[1]["run"]["qe"]["n_electrons"] == 504.0        # module docstring


def test_the_default_on_a_charged_supercell_writes_no_correction(tmp_path):
    work = _work(tmp_path)
    mgo_vacancy_cif(work)
    _ok(convert(tmp_path, work, "MgO_vO.cif", "--calc-type", "SP", "--net-charge", "2", *PBE))
    keys = pwi_of(work)
    assert keys["tot_charge"] == "2.0" and "assume_isolated" not in keys
    notes = notes_of(work)
    assert caps.N5 in notes and caps.N_MP_3D not in notes


def test_makov_payne_on_a_neutral_crystal_is_refused(tmp_path):
    work = _work(tmp_path)
    mgo_vacancy_cif(work)
    _refused(convert(tmp_path, work, "MgO_vO.cif", "--calc-type", "SP", "--net-charge", "0", "--qe-assume-isolated",
                     "makov-payne", *PBE), work, caps.R34_NEUTRAL)


@pytest.mark.parametrize("make,charge,ibrav", [
    (lambda w: mgo_vacancy_cif(w, c_over_a=1.02, name="MgO_vO_c102.cif"), "2", None), (diamond_cif, "1", 2),
    (bcc_cif, "1", -3)], ids=["strained", "fcc", "bcc"])
def test_makov_payne_on_a_charged_cell_that_is_not_simple_cubic_is_refused(tmp_path, make, charge, ibrav):
    """The one text, naming what pw.x's at2ibrav reads (``None``: a cell whose sides differ)."""
    got = caps.MP_UNEQUAL if ibrav is None else caps.MP_IBRAV.format(n=ibrav)
    work = _work(tmp_path)
    cif = make(work)
    _refused(convert(tmp_path, work, cif.name, "--calc-type", "SP", "--net-charge", charge, "--qe-assume-isolated",
                     "makov-payne", *PBE), work, caps.R34_LATTICE.format(got=got))


# --- 14. charged slabs and chains stay refused, with the reason -----------------------------------------------------

@pytest.mark.parametrize("cif,d,text", [(HBN_CIF, 2, "R8_2D"), (PA_CIF, 1, "R8_1D")], ids=["hBN", "polyacetylene"])
def test_charged_slabs_and_chains_are_refused(tmp_path, cif, d, text):
    work = _work(tmp_path)
    shutil.copyfile(cif, work / cif.name)
    _refused(convert(tmp_path, work, cif.name, "--dimensionality", str(d), "--calc-type", "SP", "--net-charge", "1",
                     *PBE), work, getattr(caps, text))


def test_the_charged_texts_pass_the_lint_and_name_what_runs():
    for text in (caps.R8, caps.R8_2D, caps.R8_1D, caps.R8_START, caps.N5, caps.N5_IMAGES, caps.N5_MT, caps.N_MP_3D,
                 caps.R34, caps.R34_NEUTRAL, caps.R34_LATTICE.format(got=caps.MP_UNEQUAL)):
        assert base.lint_reason(text) == [], text
    for text in (caps.R8_2D, caps.R8_1D):
        assert "(it runs: charged 3D cells and charged molecules)" in text
    for text in (caps.R8, caps.R8_START):
        assert text.endswith("on 3D cells and molecules)")


# --- 15. the reader and the record -----------------------------------------------------------------------------

MP_BLOCK = ("\n     *********    MAKOV-PAYNE CORRECTION    *********\n\n"
            "     Makov-Payne correction with Madelung constant =   {m}\n\n"
            "     Makov-Payne correction     {c1} Ry = {e1} eV (1st order, 1/a0)\n"
            "                                -0.00076240 Ry = -0.010 eV (2nd order, 1/a0^3)\n"
            "                                {ct} Ry = {et} eV (total)\n\n"
            "!    Total+Makov-Payne energy  =     {total} Ry\n")


def _with_block(out, block):
    text = out.read_text()
    at = text.index("   JOB DONE.")
    out.write_text(text[:at] + block + "\n" + text[at:])


def test_a_3d_makov_payne_run_stores_the_uncorrected_total_and_notes_pw_x_s_lines(tmp_path):
    """F03's diamond run with its input charged (+1) under 'mp' and pw.x's Makov-Payne block (the format of
    ``Modules/makov_payne.f90:219-227``@qe-7.4.1) before ``JOB DONE.``; no sidecar: read as 3D, the stored total is the
    XML's ``etot`` (the uncorrected energy), the block's lines and ``N_MP_3D`` go to the notes."""
    out = stage("F03_diamond_pbe_scf", tmp_path)
    pwi = out.with_suffix(".pwi")
    charged = "  ibrav = 0\n  tot_charge = 1\n  assume_isolated = 'mp'\n"
    pwi.write_text(pwi.read_text().replace("  ibrav = 0\n", charged))
    before = read.extract(out, "C", "c0")["total_energy_plus_d3_au"]
    _with_block(out, MP_BLOCK.format(m="2.8883", c1="0.71200000", e1=" 9.687", ct="0.71123760", et=" 9.677",
                                     total="-23.36451062"))
    assert read.parse_input(pwi).pbc == (True, True, True)
    ex = read.extract(out, "C", "c1")
    assert ex["total_energy_plus_d3_au"] == before                                   # etot, not the corrected line
    notes = ex["qe_notes"]
    assert caps.N_MP_3D in notes
    assert "pw.x: Makov-Payne correction with Madelung constant = 2.8883" in notes
    assert "pw.x: Makov-Payne correction 0.71200000 Ry = 9.687 eV (1st order, 1/a0)" in notes
    assert "pw.x: ! Total+Makov-Payne energy = -23.36451062 Ry" in notes
    assert not any(n.startswith("the total energy is pw.x's Total+Makov-Payne") for n in notes)


def test_a_charged_0d_makov_payne_run_stores_the_corrected_total(tmp_path):
    """F26's EC run with its input charged (+1) under 'mp': 0D by its vacuum, the stored total is pw.x's
    ``Total+Makov-Payne energy`` (Ry -> Ha), as for a neutral molecule; no 3D note."""
    out = stage("F26_ec_mt_vac20", tmp_path)
    pwi = out.with_suffix(".pwi")
    pwi.write_text(pwi.read_text().replace("assume_isolated = 'mt'", "assume_isolated = 'mp'\n  tot_charge = 1"))
    _with_block(out, MP_BLOCK.format(m="2.8373", c1="-0.03100000", e1="-0.422", ct="-0.03176240", et="-0.432",
                                     total="-139.94000000"))
    assert read.parse_input(pwi).pbc == (False, False, False)
    ex = read.extract(out, "EC", "c1")
    assert ex["total_energy_plus_d3_au"] == pytest.approx(-139.94 / 2, rel=1e-12)
    assert caps.N_MP_3D not in ex["qe_notes"]


def test_record_charged_cells_per_periodicity():
    rec = codes.get("qe").capabilities
    assert dict(rec.charged_cells) == {3: (True, ""), 2: (False, caps.R8_2D), 1: (False, caps.R8_1D), 0: (True, "")}
    base.validate_capabilities(rec, codes.get("qe"))


def test_read_back_is_the_writer_s_source(tmp_path):
    # the CIFs above go through the reader mace convert uses (a P1 cell with every site listed)
    work = _work(tmp_path)
    s = read_back(mgo_vacancy_cif(work), 3)
    assert len(s.numbers) == 63 and sorted(set(s.numbers)) == [8, 12]


# --- 16 (the CLI and MCP views; the GUI's in tests/gui/test_qe_dim_e2e.py): the Isolated-system list grays per cell --

def _isolated_prompt(tmp_path, cif, *flags):
    """The interactive ``mace convert`` Isolated-system list for ``cif`` (the Structure advanced settings opened, every
    other question at its default): its text before the prompt."""
    from test_cli_code_qe import _layout_case, driven
    from mace.codes import schema as cs
    _, _, _, layout, known = _layout_case(tmp_path)
    rx = cs.layout_regexes("QE", layout)
    rules = [{"match": rx["defaults"], "answer": "n"}, {"match": rx["expert:structure"], "answer": "y"}]
    proc, tr = driven(child_env(tmp_path), tmp_path, rules, known, "convert", "--code", "qe", "--calc-type", "SP",
                      *PBE, *flags, cif.name, cwd=cif.parent)
    assert proc.returncode in (0, 2), (proc.stderr[-3000:], tr and tr.get("error"))
    (q,) = [q["question"] for q in tr["questions"] if "isolated-system treatment" in (q.get("prompt") or q["question"])]
    return q


@pytest.mark.parametrize("charge,c_over_a,short", [("2", 1.0, None), ("0", 1.0, "for charged cells"),
                                                   ("2", 1.02, "not a simple-cubic cell")],
                         ids=["charged", "neutral", "strained"])
def test_the_cli_list_grays_makov_payne_per_cell(tmp_path, charge, c_over_a, short):
    _ase()
    work = _work(tmp_path)
    cif = mgo_vacancy_cif(work, c_over_a=c_over_a)
    q = _isolated_prompt(tmp_path, cif, "--net-charge", charge)
    line = next(ln for ln in q.splitlines() if "Makov-Payne" in ln)
    assert line.strip() == ("2: Makov-Payne" if short is None else "2: Makov-Payne (not available: %s)" % short), q
    assert "ESM (effective screening medium) (not available: for 2D slabs)" in q


def test_mcp_grays_makov_payne_with_the_check_s_text(tmp_path):
    from test_mcp_codes import Client, _base_env, _error, _ok
    _ase()
    root = tmp_path / "root"
    root.mkdir()
    mgo_vacancy_cif(root)
    mgo_vacancy_cif(root, c_over_a=1.02, name="MgO_vO_c102.cif")
    c = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    c.initialize()
    try:
        sc = _ok(c.call("setup_code_options", {"code": "qe", "structure": "MgO_vO.cif", "calc_type": "SP"}))
        iso = next(f for f in sc["fields"] if f["key"] == "qe.assume_isolated")
        assert iso["grayed"] == {"makov-payne": caps.R34_NEUTRAL, "esm": caps.ESM_CENTERED}, iso
        charged = {"qe_tot_charge": 2, "qe_assume_isolated": "makov-payne"}
        text = _error(c.call("setup_code_preview", {"code": "qe", "structure": "MgO_vO_c102.cif", "calc_type": "SP",
                                                    "values": charged}))
        assert caps.R34_LATTICE.format(got=caps.MP_UNEQUAL) in text, text
        pv = _ok(c.call("setup_code_preview", {"code": "qe", "structure": "MgO_vO.cif", "calc_type": "SP",
                                               "values": charged}))
        assert "assume_isolated = 'makov-payne'" in str(pv), pv
    finally:
        assert c.close() == 0


# --- 15 (recorded): the pw.x 7.4.1 runs of tests/data/qe/hpcc_dim read back ------------------------------------------

def test_the_recorded_charged_cubic_supercell_stores_the_uncorrected_total(tmp_path):
    """C2: pw.x ran the charged simple-cubic MgO vacancy supercell under Makov-Payne (no "defined only for cubic
    lattices" stop); read back without its sidecar it is 3D, its stored total is the uncorrected ``!`` line
    (-4835.23684422 Ry), and pw.x's Makov-Payne lines (a 9.700 eV first-order term, 29.930 eV in all) are notes with
    ``N_MP_3D``. pw.x's first-order term is q²α/L with the q it prints (504 electrons in the cell, 506 valence charges):
    4 × 2.8373 / (8.424 Å in bohr) = 0.71293 Ry (``Modules/makov_payne.f90:193``)."""
    from test_qe_dim import _ry, staged
    from mace.core.units import BOHR_TO_ANGSTROM
    out = staged("mgo_vo2_mp", tmp_path, sidecar=False)
    text = out.read_text()
    assert "charge density inside the Wigner-Seitz cell:  504.00000000" in text
    assert "Makov-Payne correction     0.71293186 Ry =  9.700 eV (1st order, 1/a0)" in text
    assert 4 * 2.8373 / (8.424 / BOHR_TO_ANGSTROM) == pytest.approx(0.71293186, abs=5e-6)
    p = read.parse_input(out.with_suffix(".pwi"))
    assert p.pbc == (True, True, True) and float(p.namelists["system"]["tot_charge"]) == 2.0
    ex = read.extract(out, "MgO_vO", "c2")
    assert _ry(out) == -4835.23684422
    assert ex["total_energy_plus_d3_au"] == pytest.approx(-4835.23684422 / 2, abs=1e-8)
    notes = ex["qe_notes"]
    assert caps.N_MP_3D in notes
    for line in ("pw.x: Makov-Payne correction 0.71293186 Ry = 9.700 eV (1st order, 1/a0)",
                 "pw.x: 2.19982569 Ry = 29.930 eV (total)", "pw.x: ! Total+Makov-Payne energy = -4833.03701853 Ry"):
        assert line in notes, notes


def test_the_recorded_charged_molecule_runs(tmp_path):
    """C1: NH₄⁺ under Martyna-Tuckerman at 15, 20 and 25 Å of vacuum (``!`` -24.99742382, -24.99742394,
    -24.99742388 Ry: within 1 meV, an isolated ion) and under Makov-Payne in the 20 Å cube (``Total+Makov-Payne``
    -24.99742489 Ry, stored; 13 μeV from MT); every input has ``tot_charge = 1.0`` and the record charge 1. The
    all-electron CRYSTAL23 PBE/aug-cc-pVTZ HOMO of the same ion is -20.9332 eV (the README); pw.x's is band 4 at Γ."""
    from test_qe_dim import _ry, staged
    mt = {}
    for case, ry in (("nh4_mt_v15", -24.99742382), ("nh4_mt", -24.99742394), ("nh4_mt_v25", -24.99742388)):
        out = staged(case, tmp_path)
        assert _ry(out) == ry
        p = read.parse_input(out.with_suffix(".pwi"))
        assert p.pbc == (False, False, False) and float(p.namelists["system"]["tot_charge"]) == 1.0
        assert sidecar_of(out.parent)[1]["run"]["charge"] == 1
        mt[case] = read.extract(out, "NH4", case)["total_energy_plus_d3_au"]
    assert (max(mt.values()) - min(mt.values())) * read.HARTREE_TO_EV < 1e-3
    out = staged("nh4_mp", tmp_path)
    mp = _ry(out, r"^!\s+Total\+Makov-Payne energy\s+=\s+(-?\d+\.\d+) Ry")
    assert mp == -24.99742489
    assert read.extract(out, "NH4", "mp")["total_energy_plus_d3_au"] == pytest.approx(mp / 2, abs=1e-8)
    assert abs(mp / 2 - mt["nh4_mt"]) * read.HARTREE_TO_EV < 10e-3
    text = staged("nh4_mt", tmp_path / "homo").read_text()
    gamma = text[text.rfind("------ SPIN UP"):].split("bands (ev):")[1].split()
    assert float(gamma[3]) == pytest.approx(-20.9332, abs=0.05)
