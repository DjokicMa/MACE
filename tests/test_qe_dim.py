"""Quantum ESPRESSO on every dimensionality pw.x 7.4.1 supports: "we should support whatever QE actually supports"
(Marcus Djokic, 2026-11-14).

pw.x 7.4.1's ``assume_isolated`` (INPUT_PW.def, PW/src/input.f90:1339-1365) has a correction for a molecule
('martyna-tuckerman'; 'makov-payne' "ONLY FOR CUBIC SYSTEMS", which with ``ibrav=0`` pw.x checks itself through
``at2ibrav``, input.f90:1698-1703) and for a 2D slab ('2D'; 'esm', the slab "centered around z=0" with ``esm_bc``,
whose default 'pbc' is "regular periodic calculation (no ESM)"), and none for a chain. So MACE writes 0D molecules in
a Martyna-Tuckerman box by default, Makov-Payne in a cubic box and a plain periodic box on request, ESM on a 2D slab
centered at z = 0 with ``esm_bc='bc1'``, and reads 'esm' as 2D and 'mp' by its vacuum.

Every case through ``mace convert`` runs ``mace_cli`` as a subprocess with ``cwd=`` set, an isolated site file and the
test pseudopotential root (``tests/test_cli_code_qe.py``'s child). V2: the EC molecule and its pw.x input are
``tests/data/qe/hpcc/ec_0d_mt_vac20`` (pw.x 7.4.1 ran it: ``!`` -139.97123760 Ry; the CRYSTAL23 all-electron PBE
reference agrees on the HOMO to 1.8 meV, that folder's README); the E6 box 22.729181 × 23.837782 × 22.860513 Å is
F26's (``tests/test_codes_qe_write.py``); the Makov-Payne line is pw.x's own format
(``Modules/makov_payne.f90:226-227``@qe-7.4.1: ``'(/"!    Total+Makov-Payne energy  = ",F16.8," Ry")'``).
"""
import json
import math
import shutil
from pathlib import Path

import pytest

from mace import codes
from mace.codes import labels
from mace.codes.qe import capabilities as caps
from mace.codes.qe import read
from mace.codes.qe import write
from mace.core.refusal import Refusal
from mace.core.units import BOHR_TO_ANGSTROM

import qe_cells as cells
from test_cli_code_qe import (DIAMOND_CIF, EC_CIF, HBN_CIF, PA_CIF, _ase, child_env, flags_for, mace, read_back,
                              sidecar_of, user_site, written)
from test_codes_qe_read import pwi as hand_pwi
from test_codes_qe_read import stage
from test_codes_qe_write import DATA, _ec_molecule, pwi_keys

PQ_EC = DATA / "hpcc" / "ec_0d_mt_vac20" / "EC_dft_qe_sp_PBE_pdnc04.pwi"
#: F26's E6 box at 20 Å vacuum (tests/test_codes_qe_write.py, F26_ec_mt_vac20.pwi CELL_PARAMETERS)
E6_BOX = (22.729181, 23.837782, 22.860513)
PBE = ("--method-functional", "PBE", "--method-dispersion", "none")
#: the synthetic UPFs of ``user_site`` carry no cutoff hints
CUT = ("--qe-ecutwfc", "60")


def _work(tmp_path, name="w"):
    work = tmp_path / name
    work.mkdir()
    return work


def ec_cif(folder):
    """F26's EC molecule as PQ's ``mkec.py`` wrote it: ASE ``center(vacuum=10.0)``, P1, ``EC.cif``."""
    _ase()
    from ase import Atoms
    from ase.io import write as ase_write
    ec = _ec_molecule()
    symbols = {1: "H", 6: "C", 8: "O"}
    atoms = Atoms([symbols[z] for z in ec.numbers], positions=[list(p) for p in ec.positions])
    atoms.center(vacuum=10.0)
    atoms.pbc = True
    path = folder / "EC.cif"
    ase_write(str(path), atoms, format="cif")
    return path


def convert(tmp_path, work, *args, site=""):
    """``mace convert --code qe --batch`` in ``work``; it reads the CIF with ASE (skipped without it)."""
    _ase()
    return mace(child_env(tmp_path, site), "convert", "--code", "qe", "--batch", *args, cwd=work)


def pwi_of(work):
    (pwi,) = [p for p in written(work) if p.suffix == ".pwi"]
    return pwi


def lattice(keys):
    return [[float(x) for x in row.split()] for row in keys["CELL_PARAMETERS"]]


def fractions(keys):
    return [[float(x) for x in row.split()[1:4]] for row in keys["ATOMIC_POSITIONS"]]


def notes_of(work):
    return sidecar_of(work)[1]["run"]["qe"]["notes"]


def _sides(box):
    return {k: write._fmt_float(v, ".6g") for k, v in zip("abc", box)}


# --- 1. PQ's F26 geometry: the input pw.x ran ---------------------------------------------------------------------

def test_ec_is_written_in_a_martyna_tuckerman_box_equal_to_pq_s_input(tmp_path):
    """Test 1: F26's EC in PQ's 10 Å P1 CIF, ``--dimensionality 0``, PBE without dispersion: the bundled PBE table,
    MT, Γ only and the E6 box; the ``.pwi`` is the one pw.x ran in ``ec_0d_mt_vac20``, byte for byte."""
    work = _work(tmp_path)
    ec_cif(work)
    proc = convert(tmp_path, work, "EC.cif", "--dimensionality", "0", "--calc-type", "SP", *PBE)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    pwi = pwi_of(work)
    assert pwi.name == "EC_dft_qe_sp_PBE_pdnc04.pwi"
    keys = pwi_keys(pwi.read_text(encoding="utf-8"))
    assert keys["assume_isolated"] == "'martyna-tuckerman'" and keys["K_POINTS"] == ["1 1 1 0 0 0"]
    box = [row[i] for i, row in enumerate(lattice(keys))]
    assert box == pytest.approx(E6_BOX, abs=2e-6)
    assert pwi.read_bytes() == PQ_EC.read_bytes()
    side = sidecar_of(work)[1]
    assert side["periodicity"] == 0
    assert caps.N1.format(**_sides(box)) in side["run"]["qe"]["notes"]
    assert "experimental" not in json.loads(side["run"]["flags_json"] or "{}")


def test_the_suite_ec_cif_gets_its_own_box(tmp_path):
    """Test 1b: the suite's ``EC_opt.cif`` (its extents differ from F26's in the fifth decimal): MT, Γ only, its own
    ``box_0d`` at the default 20 Å; no comparison with PQ's file."""
    work = _work(tmp_path)
    shutil.copyfile(EC_CIF, work / EC_CIF.name)
    proc = convert(tmp_path, work, EC_CIF.name, "--dimensionality", "0", "--calc-type", "SP", *PBE)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    keys = pwi_keys(pwi_of(work).read_text(encoding="utf-8"))
    assert keys["assume_isolated"] == "'martyna-tuckerman'" and keys["K_POINTS"] == ["1 1 1 0 0 0"]
    ec = read_back(work / EC_CIF.name, 0)
    extents = [max(p[k] for p in ec.positions) - min(p[k] for p in ec.positions) for k in range(3)]
    box = [row[i] for i, row in enumerate(lattice(keys))]
    assert box == pytest.approx(write.box_0d(extents, 20.0), abs=1e-6)
    assert lattice(keys)[0][1:] == [0.0, 0.0] and lattice(keys)[1][::2] == [0.0, 0.0]


# --- 2. OPT: the atoms relax, the box does not ----------------------------------------------------------------------

def test_ec_opt_relaxes_the_atoms_only_and_a_cell_relaxation_is_r22(tmp_path):
    work = _work(tmp_path)
    ec_cif(work)
    proc = convert(tmp_path, work, "EC.cif", "--dimensionality", "0", "--calc-type", "OPT", *PBE)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    keys = pwi_keys(pwi_of(work).read_text(encoding="utf-8"))
    assert keys["calculation"] == "'relax'" and keys["assume_isolated"] == "'martyna-tuckerman'"
    assert "&CELL" not in pwi_of(work).read_text(encoding="utf-8")
    opts = sidecar_of(work)[1]["run"]["options"]
    assert opts["opt.cell_relax"] == {"value": False, "origin": "policy", "note": write.NOTE_0D_ATOMS_ONLY}
    again = _work(tmp_path, "relax-cell")
    ec_cif(again)
    proc = convert(tmp_path, again, "EC.cif", "--dimensionality", "0", "--calc-type", "OPT", "--opt-cell-relax",
                   *PBE)
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert caps.R22 in proc.stderr
    assert written(again) == []


# --- 3. the record, the lists and the texts ----------------------------------------------------------------------

def test_the_record_offers_0d_with_no_caption_and_no_scope():
    from mace.codes import base
    from mace.core.selection import OfferContext, PartialSelection
    rec = codes.get("qe").capabilities
    assert rec.periodicities == {3: ("supported", ""), 2: ("supported", ""), 1: ("supported", ""),
                                 0: ("supported", "")}
    got = base.offer("qe", "SP", _ec_molecule(), None)
    assert not isinstance(got, Refusal), got
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=0, extra={"method_class": "dft"})
    zero = {c.value: c for c in base.options(sel, ctx=OfferContext())["dimensionality"]}[0]
    assert zero.offered and zero.short == "" and zero.reason == ""
    assert codes.entry("qe").scope == ()
    assert ("qe", "dimensionality", 0) not in labels.SHORT_REASONS
    assert not hasattr(caps, "R2")
    for text in list(caps.strings().values()) + [v for k, v in labels.SHORT_REASONS.items() if k[0] == "qe"]:
        for word in ("periodic structures only", "not offered until", "experimental"):
            assert word not in text, text


def test_mcp_lists_0d_offered_for_a_molecule(tmp_path):
    from test_mcp_codes import Client, _base_env, _ok
    _ase()
    root = tmp_path / "root"
    root.mkdir()
    shutil.copyfile(EC_CIF, root / EC_CIF.name)
    c = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    c.initialize()
    try:
        sc = _ok(c.call("setup_code_options", {"code": "qe", "structure": EC_CIF.name, "calc_type": "SP"}))
    finally:
        assert c.close() == 0
    zero = next(ch for ch in sc["axes"]["dimensionality"] if ch["value"] == 0)
    assert zero["offered"] is True and not zero.get("reason") and not zero.get("short"), zero
    assert sc["detected_dimensionality"] == 0 and not sc["refusals"], sc


# --- 4. Makov-Payne on a molecule: a cubic box ----------------------------------------------------------------------

def test_makov_payne_writes_a_cubic_box_on_a_molecule(tmp_path):
    work = _work(tmp_path)
    ec_cif(work)
    proc = convert(tmp_path, work, "EC.cif", "--dimensionality", "0", "--calc-type", "SP", "--qe-assume-isolated",
                   "makov-payne", *PBE)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    keys = pwi_keys(pwi_of(work).read_text(encoding="utf-8"))
    assert keys["assume_isolated"] == "'makov-payne'" and keys["K_POINTS"] == ["1 1 1 0 0 0"]
    lat = lattice(keys)
    side = max(E6_BOX)
    assert [lat[i][i] for i in range(3)] == pytest.approx([side] * 3, abs=2e-6)
    assert lat[0][0] == lat[1][1] == lat[2][2]                             # at2ibrav reads it as simple cubic (1)
    assert all(lat[i][j] == 0.0 for i in range(3) for j in range(3) if i != j)
    fr = fractions(keys)
    for k in range(3):                                                     # the molecule centered in the cube
        assert (max(f[k] for f in fr) + min(f[k] for f in fr)) / 2 == pytest.approx(0.5, abs=1e-9)
    assert caps.N1_MP.format(a=write._fmt_float(lat[0][0], ".6g")) in notes_of(work)


@pytest.mark.parametrize("cif,d,text", [(DIAMOND_CIF, 3, "R34_NEUTRAL"), (HBN_CIF, 2, "R34"), (PA_CIF, 1, "R34")],
                         ids=["diamond", "hBN", "polyacetylene"])
def test_makov_payne_off_a_molecule_is_refused(cif, d, text, tmp_path):
    # a neutral crystal gets the charged-cell text (Makov-Payne on a charged simple-cubic cell:
    # tests/test_qe_charged_cells.py)
    work = _work(tmp_path)
    shutil.copyfile(cif, work / cif.name)
    proc = convert(tmp_path, work, cif.name, "--dimensionality", str(d), "--qe-assume-isolated", "makov-payne", *PBE,
                   *CUT, site=user_site(tmp_path))
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert getattr(caps, text) in proc.stderr
    assert written(work) == []


def _mp_run(tmp_path, *, total_line="!    Total+Makov-Payne energy  =     -139.97200000 Ry"):
    """F26's pw.x run with its input's ``assume_isolated`` set to 'mp' and pw.x's Makov-Payne block (the format of
    ``Modules/makov_payne.f90``@qe-7.4.1, the corrected line last) before ``JOB DONE.``; no sidecar."""
    out = stage("F26_ec_mt_vac20", tmp_path)
    pwi = out.with_suffix(".pwi")
    pwi.write_text(pwi.read_text().replace("assume_isolated = 'mt'", "assume_isolated = 'mp'"))
    block = ("\n     *********    MAKOV-PAYNE CORRECTION    *********\n\n"
             "     Makov-Payne correction with Madelung constant =   2.8373\n\n"
             "     Makov-Payne correction     -0.00000000 Ry =  0.000 eV (1st order, 1/a0)\n"
             "                                -0.00076240 Ry = -0.010 eV (2nd order, 1/a0^3)\n"
             "                                -0.00076240 Ry = -0.010 eV (total)\n\n" + total_line + "\n")
    text = out.read_text()
    at = text.index("   JOB DONE.")
    out.write_text(text[:at] + block + "\n" + text[at:])
    return out


def test_a_0d_makov_payne_run_stores_the_corrected_total(tmp_path):
    """D3: a 0D Makov-Payne run stores pw.x's ``Total+Makov-Payne energy`` (Ry -> Ha); the uncorrected total (the
    XML's ``etot``, else the ``!`` line) goes to the notes."""
    out = _mp_run(tmp_path)
    assert read.parse_input(out.with_suffix(".pwi")).pbc == (False, False, False)
    f = read.facts(out)
    assert f.energy_ev == pytest.approx(-139.972 / 2 * read.HARTREE_TO_EV, rel=1e-12)
    ex = read.extract(out, "EC", "c1")
    assert ex["total_energy_plus_d3_au"] == pytest.approx(-139.972 / 2, rel=1e-12)
    assert read.NOTE_MP_0D.format(e=write._fmt_float(-139.97123760 / 2, ".10g")) in ex["qe_notes"]
    # the reader's Ha branch (read._MP_TOTAL_RE "(Ry|Ha)") comes from the source only (C-18): Modules/makov_payne.f90
    # @qe-7.4.1 prints this line in Ha at :215-216 with output_in_hartree, else in Ry at :225-226; no recorded run is in Ha
    # the "!" line is still the uncorrected energy (classify.BANG_RE never matches the corrected line)
    assert read._Run(out).energy_ry() == pytest.approx(-139.97123760)


# --- 5. ESM on a 2D slab: centered at z = 0, esm_bc written ----------------------------------------------------------

@pytest.mark.parametrize("kind", ["SP", "OPT"])
def test_esm_on_hbn_centers_the_layer_at_z_0(kind, tmp_path):
    work = _work(tmp_path)
    shutil.copyfile(HBN_CIF, work / HBN_CIF.name)
    proc = convert(tmp_path, work, HBN_CIF.name, "--dimensionality", "2", "--calc-type", kind,
                   "--qe-assume-isolated", "esm", *PBE, *CUT, site=user_site(tmp_path))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    keys = pwi_keys(pwi_of(work).read_text(encoding="utf-8"))
    assert keys["assume_isolated"] == "'esm'" and keys["esm_bc"] == "'bc1'"
    assert all(abs(f[2]) < 1e-9 for f in fractions(keys))                 # a flat layer: z = 0
    if kind == "OPT":
        assert keys["calculation"] == "'vc-relax'" and keys["cell_dofree"] == "'2Dxy'"
    opts = sidecar_of(work)[1]["run"]["options"]
    assert opts["qe.esm_bc"]["value"] == "bc1" and opts["qe.esm_bc"]["origin"] == "policy"


def _bilayer():
    """An AA' hBN bilayer (3.33 Å apart) given in the middle of its cell, as a CIF gives a slab."""
    a, c = cells.HBN_A, 20.0
    cell = cells.cell_from_parameters(a, a, c, gamma=120.0)
    dz = 3.33 / c
    frac = ((1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.5), (1 / 3, 2 / 3, 0.5 + dz), (2 / 3, 1 / 3, 0.5 + dz))
    return cells.from_fractions((5, 7, 7, 5), frac, cell, pbc=(True, True, False))


def test_esm_on_a_bilayer_given_mid_cell_writes_unwrapped_negative_z(tmp_path):
    from test_cli_code_qe import p1_cif
    work = _work(tmp_path)
    p1_cif(_bilayer(), work / "bilayer.cif")
    proc = convert(tmp_path, work, "bilayer.cif", "--dimensionality", "2", "--qe-assume-isolated", "esm", *PBE,
                   *CUT, site=user_site(tmp_path))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    keys = pwi_keys(pwi_of(work).read_text(encoding="utf-8"))
    z = [f[2] for f in fractions(keys)]
    assert min(z) < 0 < max(z) and all(abs(x) < 0.5 for x in z)
    assert abs((max(z) + min(z)) / 2) < 1e-6
    c = lattice(keys)[2][2]
    assert (max(z) - min(z)) * c == pytest.approx(3.33, abs=1e-6)          # no wrap: the layers stay 3.33 Å apart


def test_a_given_esm_bc_is_written_as_given(tmp_path):
    work = _work(tmp_path)
    shutil.copyfile(HBN_CIF, work / HBN_CIF.name)
    proc = convert(tmp_path, work, HBN_CIF.name, "--dimensionality", "2", "--qe-assume-isolated", "esm",
                   *flags_for("qe", "SP", {"qe.esm_bc": "bc3"}), *PBE, *CUT, site=user_site(tmp_path))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert pwi_keys(pwi_of(work).read_text(encoding="utf-8"))["esm_bc"] == "'bc3'"


@pytest.mark.parametrize("cif,d", [(DIAMOND_CIF, 3), (PA_CIF, 1), (EC_CIF, 0)], ids=["diamond", "polyacetylene", "EC"])
def test_esm_off_a_slab_is_refused(cif, d, tmp_path):
    work = _work(tmp_path)
    shutil.copyfile(cif, work / cif.name)
    proc = convert(tmp_path, work, cif.name, "--dimensionality", str(d), "--qe-assume-isolated", "esm", *PBE,
                   *CUT, site=user_site(tmp_path))
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-3000:]
    assert caps.ESM_CENTERED in proc.stderr
    assert written(work) == []


# --- 6. no correction on a molecule: a periodic box --------------------------------------------------------------

def test_no_correction_on_a_molecule_writes_a_periodic_box(tmp_path):
    work = _work(tmp_path)
    ec_cif(work)
    proc = convert(tmp_path, work, "EC.cif", "--dimensionality", "0", "--calc-type", "SP", "--qe-assume-isolated",
                   "none", *PBE)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    text = pwi_of(work).read_text(encoding="utf-8")
    keys = pwi_keys(text)
    assert "assume_isolated" not in keys and keys["K_POINTS"] == ["1 1 1 0 0 0"]
    box = [row[i] for i, row in enumerate(lattice(keys))]
    assert box == pytest.approx(E6_BOX, abs=2e-6)
    side = sidecar_of(work)[1]
    vacuum = write._fmt_float(side["run"]["vacuum_A"], ".6g")
    assert caps.N1_NONE.format(v=vacuum, **_sides(box)) in side["run"]["qe"]["notes"]


def test_a_given_vacuum_the_pad_rule_raises_is_noted(tmp_path):
    """D2: at 5 Å the 2 × (extent + 10 bohr) term sets every side of EC's box, and the note says so."""
    work = _work(tmp_path)
    ec_cif(work)
    proc = convert(tmp_path, work, "EC.cif", "--dimensionality", "0", "--calc-type", "SP", "--qe-vacuum", "5", *PBE)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    keys = pwi_keys(pwi_of(work).read_text(encoding="utf-8"))
    ec = _ec_molecule()
    extents = [max(p[k] for p in ec.positions) - min(p[k] for p in ec.positions) for k in range(3)]
    want = [2 * (e + 10 * BOHR_TO_ANGSTROM) for e in extents]
    box = [row[i] for i, row in enumerate(lattice(keys))]
    assert box == pytest.approx(want, abs=2e-6)
    raised = write.NOTE_BOX_0D_RAISED.format(sides=" × ".join(write._fmt_float(x, ".6g") for x in box))
    assert raised in notes_of(work)


# --- 7. the reader: 'mp' by its vacuum, 'esm' as 2D, nothing unvalidated ---------------------------------------------

def test_an_mp_input_without_a_sidecar_reads_its_periodicity_from_the_vacuum(tmp_path):
    out = _mp_run(tmp_path)
    p = read.parse_input(out.with_suffix(".pwi"))
    assert p.pbc == (False, False, False)
    assert not any("is read as a 3D periodic cell" in n for n in p.notes)
    assert p.unvalidated_features == ()
    # a charged simple-cubic diamond supercell with 'mp' is a crystal: 3D with today's note
    a = cells.DIAMOND_A
    rows = "".join("  C %.10f %.10f %.10f\n" % f for f in cells.DIAMOND_SITES)
    inp = hand_pwi(tmp_path / "c8_mp.pwi", "  ibrav = 0\n  nat = 8\n  ntyp = 1\n  ecutwfc = 60\n  tot_charge = 1\n"
                   "  assume_isolated = 'mp'\n",
                   "ATOMIC_SPECIES\n  C 12.011 C.upf\nCELL_PARAMETERS angstrom\n  %s 0 0\n  0 %s 0\n  0 0 %s\n"
                   "ATOMIC_POSITIONS crystal\n%sK_POINTS automatic\n  2 2 2 0 0 0\n" % (a, a, a, rows))
    p = read.parse_input(inp)
    assert p.pbc == (True, True, True)
    assert "assume_isolated = 'mp' is read as a 3D periodic cell" in p.notes
    assert not any(f.startswith("assume_isolated") for f in p.unvalidated_features)


def test_an_esm_input_reads_as_2d(tmp_path):
    a = cells.HBN_A
    inp = hand_pwi(tmp_path / "hbn_esm.pwi", "  ibrav = 0\n  nat = 2\n  ntyp = 2\n  ecutwfc = 60\n"
                   "  assume_isolated = 'esm'\n  esm_bc = 'bc1'\n",
                   "ATOMIC_SPECIES\n  B 10.81 B.upf\n  N 14.007 N.upf\nCELL_PARAMETERS angstrom\n"
                   "  %s 0 0\n  %s %s 0\n  0 0 20\nATOMIC_POSITIONS crystal\n  B 0.3333333333 0.6666666667 0\n"
                   "  N 0.6666666667 0.3333333333 0\nK_POINTS automatic\n  6 6 1 0 0 0\n"
                   % (a, -a / 2, a * math.sqrt(3) / 2))
    p = read.parse_input(inp)
    assert p.pbc == (True, True, False)
    assert not any(f.startswith("assume_isolated") for f in p.unvalidated_features)
    assert not any("is read as a 3D periodic cell" in n for n in p.notes)


# --- §8: the recorded pw.x 7.4.1 runs (tests/data/qe/hpcc_dim, its README) read back --------------------------------

HPCC_DIM = DATA / "hpcc_dim"


def staged(case, tmp_path, *, sidecar=True):
    """Copy recorded run ``case`` into ``tmp_path/case`` (``.gz`` files gunzipped; the sidecar left out on request) and
    return its ``.pwo``."""
    import gzip
    entry = json.loads((HPCC_DIM / "MANIFEST.json").read_text())[case]
    dest = tmp_path / case
    dest.mkdir(parents=True)
    for name in entry["files"]:
        if name.endswith(".mace.json") and not sidecar:
            continue
        src = HPCC_DIM / case / name
        if name.endswith(".gz"):
            (dest / name[:-3]).write_bytes(gzip.decompress(src.read_bytes()))
        else:
            shutil.copyfile(src, dest / name)
    (out,) = dest.glob("*.pwo")
    return out


def _ry(out, pattern=r"^!\s+total energy\s+=\s+(-?\d+\.\d+) Ry"):
    import re
    return float(re.findall(pattern, out.read_text(), re.M)[-1])


#: (case, periodicity read back, pw.x's printed total energy in Ry: the stored total is it / 2 to the printed digits)
RECORDED = [("ec_mt_pbe", 0, -139.97123760), ("o2_mt", 0, -65.83479430), ("hbn_esm", 2, -26.81666428),
            ("hbn_2d_sp", 2, -26.81666427), ("bilayer_esm", 2, -53.63188950), ("ec_mt_cubic", 0, -139.97123469)]
PBC = {0: (False, False, False), 2: (True, True, False), 3: (True, True, True)}


@pytest.mark.parametrize("case,d,ry", RECORDED, ids=[c[0] for c in RECORDED])
def test_a_recorded_run_reads_back(case, d, ry, tmp_path):
    out = staged(case, tmp_path)
    assert _ry(out) == ry                                                  # the line pw.x printed (V2)
    assert read.parse_input(out.with_suffix(".pwi")).pbc == PBC[d]
    ex = read.extract(out, case, "c1")
    assert ex["total_energy_plus_d3_au"] == pytest.approx(ry / 2, abs=1e-8)
    assert "JOB DONE." in out.read_text()


def test_the_recorded_ec_input_is_pq_s(tmp_path):
    """D1: MACE at this head wrote PQ's input byte for byte, and pw.x gave PQ's ``!`` line."""
    out = staged("ec_mt_pbe", tmp_path)
    assert out.with_suffix(".pwi").read_bytes() == PQ_EC.read_bytes()
    assert "Stress calculation not meaningful in isolated systems" in out.read_text()


def test_the_recorded_relax_moves_the_atoms_only(tmp_path):
    """D3: a 0D OPT is ``relax`` (no cell relaxation, no stress: pw.x switches it off under Martyna-Tuckerman); pw.x
    converged it (``bfgs converged in 6 scf cycles and 4 bfgs steps``) and the stored total is its final energy."""
    out = staged("ec_mt_relax", tmp_path)
    text = out.read_text()
    assert pwi_keys(out.with_suffix(".pwi").read_text())["calculation"] == "'relax'"
    assert "Stress calculation not meaningful in isolated systems" in text and "total   stress" not in text
    assert "bfgs converged in   6 scf cycles and   4 bfgs steps" in text
    ex = read.extract(out, "EC", "c1")
    assert ex["total_energy_plus_d3_au"] == pytest.approx(-139.9869747532 / 2, abs=1e-9)


def test_the_recorded_o2_run_is_a_triplet(tmp_path):
    """D4: ``total magnetization = 2.00 Bohr mag/cell`` (O₂'s triplet), stored as such."""
    out = staged("o2_mt", tmp_path)
    assert "total magnetization       =     2.00 Bohr mag/cell" in out.read_text()
    assert read.extract(out, "O2", "c1")["qe_total_magnetization_mub"] == pytest.approx(2.0, abs=1e-6)


def test_the_recorded_esm_runs_echo_bc1_and_agree_with_2d(tmp_path):
    """D6: pw.x echoes ESM's vacuum-slab-vacuum boundary (``esm_bc = 'bc1'``, the discriminating check); the neutral
    layer's ESM and '2D' energies agree within 1 meV/atom; the bilayer given mid-cell ran with z of both signs; an
    'esm' input without its sidecar reads as 2D."""
    esm, two = staged("hbn_esm", tmp_path), staged("hbn_2d_sp", tmp_path)
    assert "Boundary Conditions: Vacuum-Slab-Vacuum" in esm.read_text()
    assert pwi_keys(esm.with_suffix(".pwi").read_text())["esm_bc"] == "'bc1'"
    assert "The code is running with the 2D cutoff" in two.read_text()
    assert abs(_ry(esm) - _ry(two)) / 2 * read.HARTREE_TO_EV < 1e-3 * 2
    bi = staged("bilayer_esm", tmp_path)
    z = [f[2] for f in fractions(pwi_keys(bi.with_suffix(".pwi").read_text()))]
    assert min(z) < 0 < max(z) and abs((max(z) + min(z)) / 2) < 1e-6
    assert "Boundary Conditions: Vacuum-Slab-Vacuum" in bi.read_text()
    bare = staged("hbn_esm", tmp_path / "bare", sidecar=False)
    assert read.parse_input(bare.with_suffix(".pwi")).pbc == (True, True, False)


def test_the_recorded_makov_payne_molecule_stores_the_corrected_total(tmp_path):
    """D5: pw.x accepted the cubic ``ibrav=0`` box and printed its Makov-Payne block; the stored total is the
    ``Total+Makov-Payne energy`` line (-139.97123252 Ry), the uncorrected ``!`` line (-139.97142740 Ry) is noted, and it is
    within 1 meV of Martyna-Tuckerman in the same cube (``ec_mt_cubic``, -139.97123469 Ry); without its sidecar the
    input reads as 0D by its vacuum."""
    out = staged("ec_mp", tmp_path)
    text = out.read_text()
    assert "Makov-Payne correction with Madelung constant =   2.8373" in text and "Error" not in text
    mp = _ry(out, r"^!\s+Total\+Makov-Payne energy\s+=\s+(-?\d+\.\d+) Ry")
    assert (mp, _ry(out)) == (-139.97123252, -139.97142740)
    ex = read.extract(out, "EC", "c1")
    assert ex["total_energy_plus_d3_au"] == pytest.approx(mp / 2, abs=1e-8)
    assert any(n.startswith("the total energy is pw.x's Total+Makov-Payne energy; the uncorrected total is -69.9857")
               for n in ex["qe_notes"])
    mt = _ry(staged("ec_mt_cubic", tmp_path))
    assert abs(mp - mt) / 2 * read.HARTREE_TO_EV < 1e-3
    lat = lattice(pwi_keys(out.with_suffix(".pwi").read_text()))
    assert lat == lattice(pwi_keys(staged("ec_mt_cubic", tmp_path / "again").with_suffix(".pwi").read_text()))
    bare = staged("ec_mp", tmp_path / "bare", sidecar=False)
    assert read.parse_input(bare.with_suffix(".pwi")).pbc == (False, False, False)


def test_the_recorded_runs_are_the_manifest_s():
    """Every file of tests/data/qe/hpcc_dim is in its MANIFEST with its size: at most 64 KiB a file, 1 MB in all."""
    man = json.loads((HPCC_DIM / "MANIFEST.json").read_text())
    listed = {"%s/%s" % (case, name): e["bytes"] for case, entry in man.items() for name, e in entry["files"].items()}
    here = {p.relative_to(HPCC_DIM).as_posix(): p.stat().st_size for p in HPCC_DIM.rglob("*")
            if p.is_file() and p.parent != HPCC_DIM}
    assert here == listed
    assert max(here.values()) <= 64 * 1024 and sum(here.values()) <= 1000 * 1024
