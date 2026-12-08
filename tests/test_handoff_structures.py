"""PX-B: another code's structure into CRYSTAL through the CIF route ``mace convert`` takes
(``mace/codes/crystal/handoff_in.py``), QE's site moments as CRYSTAL ``ATOMSPIN`` (``mace/codes/crystal/atomspin.py``),
the ``CalculationSpec`` branches of ``CrystalBackend.write_input``/``stage_restart`` (CODES B4) and the k mesh
handed from a CRYSTAL parent re-mapped onto the cell ``qe/write.py`` writes (contracts/MIXED.md §2.1, §2.4 item 3,
§2.6; X-M10, X-M11, X-m14).

V2 sources: the QE fixtures under ``tests/data/qe/`` (the XML ``output/atomic_structure`` cells and positions in
bohr, the ``.pwo`` lines quoted beside each number), spglib's groups on the QE final structures at the two
tolerances (recorded in the PX-B hand-off, step 0), the CRYSTAL23 manual (``ATOMSPIN``, pp. 98-99), the
CRYSTAL23 outputs committed in ``tests/data/handoff_structures/`` (a ``TESTGEOM`` run and an SCF start of the NiO
deck on an HPCC dev node), ``tests/data/hpcc_116/soc/CsPbI3_soc.out`` for CRYSTAL's atom order, and hand
calculations in the comments. Every fixture is copied (and gunzipped) into ``tmp_path``; product code never reads
a ``.gz``. The reference deck is ``mace convert --batch`` run as a subprocess on the same CIF and options file.
"""
import gzip
import json
import math
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env, run_mace
from mace import codes
from mace.codes.base import lint_reason
from mace.core.calculation import CalculationSpec
from mace.core.handoff import structure_for_child
from mace.core.methods import MethodDescriptor
from mace.core.refusal import RefusedError
from mace.core.run import RunHandle

BOHR = 0.529177210544              # Å per bohr (CODATA 2022), the factor QE's XML lengths are multiplied by
QE = REPO_ROOT / "tests" / "data" / "qe"
QE_MANIFEST = json.loads((QE / "MANIFEST.json").read_text(encoding="utf-8"))["fixtures"]
LAMMPS = REPO_ROOT / "tests" / "data" / "lammps"
LAMMPS_ROWS = {r["id"]: r for r in json.loads((LAMMPS / "MANIFEST.json").read_text(encoding="utf-8"))["runs"]}
HANDOFF = REPO_ROOT / "tests" / "data" / "handoff_structures"


def _needs_deck_stack():
    """A CIF is written and read back through ASE (``cifout``) and NewCifToD12 reads every CIF through ASE
    (``NewCifToD12.py`` main refuses without it); CI's interpreters install neither ASE (requirements-test.txt)."""
    pytest.importorskip("ase", reason="the CIF route needs ASE (cifout and NewCifToD12 read CIFs through it)")
    pytest.importorskip("spglib", reason="the CIF route detects symmetry with spglib")


# --- fixtures assembled in tmp_path ------------------------------------------------------------------------------

def stage_qe(fid, tmp_path, *, periodicity=None) -> Path:
    """QE fixture ``fid`` copied into ``tmp_path`` (``.gz`` gunzipped); ``periodicity`` writes the sidecar a MACE
    QE run keeps beside its input (``{"periodicity": d}``, ``qe/write.py`` record; ``qe/read.py`` ``_pbc``)."""
    dest = tmp_path / "qe" / fid
    dest.mkdir(parents=True, exist_ok=True)
    for name in QE_MANIFEST[fid]["files"]:
        data = (QE / fid / name).read_bytes()
        (dest / (name[:-3] if name.endswith(".gz") else name)).write_bytes(
            gzip.decompress(data) if name.endswith(".gz") else data)
    if periodicity is not None:
        (dest / (fid + ".mace.json")).write_text(json.dumps({"periodicity": periodicity}), encoding="utf-8")
    return dest / (fid + ".pwo")


def qe_parent(fid, tmp_path, **kw):
    """QE's final structure of ``fid`` as the handoff hands it to a CRYSTAL child (``structure_for_child``)."""
    s = codes.get("qe").final_structure(stage_qe(fid, tmp_path, **kw))
    return structure_for_child(s, child_code="crystal", parent_code="qe",
                               magmom_source="site_moments" if s.magmoms else "none")


def _put(src: Path, dest: Path) -> None:
    name = src.name[:-3] if src.name.endswith(".gz") else src.name
    (dest / name).write_bytes(gzip.decompress(src.read_bytes()) if src.name.endswith(".gz") else src.read_bytes())


def assemble_lammps(rid, dest: Path) -> Path:
    """The run folder of MANIFEST row ``rid`` (PL-C's assembly rule, ``tests/test_codes_lammps_read.py``): the
    golden's files, then the row's own; returns ``job.log``."""
    row = LAMMPS_ROWS[rid]
    dest.mkdir(parents=True, exist_ok=True)
    golden = row["golden"][len("golden:"):].replace(",", " ").split()[0]
    for f in sorted((LAMMPS / "golden_inputs" / golden).iterdir()):
        _put(f, dest)
    for f in row["files"]:
        _put(LAMMPS / rid / f["name"], dest)
    return dest / "job.log"


def qe_xml(fid, tmp_path):
    stage_qe(fid, tmp_path)
    return ET.parse(tmp_path / "qe" / fid / (fid + ".xml")).getroot()


def xml_cell(root):
    """``output/atomic_structure/cell/a1..a3`` in Å."""
    return [[float(x) * BOHR for x in root.find("output/atomic_structure/cell/a%d" % i).text.split()] for i in (1, 2, 3)]


def xml_positions(root):
    """``output/atomic_structure/atomic_positions/atom`` in Å."""
    return [[float(x) * BOHR for x in a.text.split()]
            for a in root.find("output/atomic_structure/atomic_positions").findall("atom")]


# --- calculations, decks, the reference -------------------------------------------------------------------------

def hse06_d3():
    from mace.methods import dft
    return dft.descriptor("HSE06-D3")        # MACE's CRYSTAL default (decision 43)


def crystal_calc(method=None, calc_type="SP", **settings):
    return CalculationSpec(method=method or hse06_d3(), calc_type=calc_type, code="crystal", settings=settings)


def write_crystal(structure, job: Path, calc=None):
    job.mkdir(parents=True, exist_ok=True)
    paths = codes.get("crystal").write_input(calc or crystal_calc(), job, structure=structure, parent=None,
                                             job_name="x")
    assert paths == [job / "x.d12"]
    return paths[0]


def reference_deck(job: Path, tmp_path: Path) -> str:
    """``mace convert --batch`` on the CIF and options file ``write_input`` kept, in a fresh folder."""
    from mace.codes.crystal import handoff_in
    ref = tmp_path / ("ref-" + job.name)
    cif, out = ref / "cif", ref / "out"
    cif.mkdir(parents=True)
    out.mkdir()
    shutil.copyfile(job / "x.handoff" / "x.cif", cif / "x.cif")
    env = mace_env(ref, MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG=str(ref / "site.toml"))
    r = run_mace("convert", "--batch", "--options-file", job / "x.handoff" / handoff_in.OPTIONS_FILE,
                 "--cif-dir", cif, "--output-dir", out, cwd=ref, env=env, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    decks = sorted(out.glob("*.d12"))
    assert len(decks) == 1, decks
    return decks[0].read_text()


def reference_refusal(job: Path, tmp_path: Path) -> str:
    """The reason ``mace convert --batch`` prints (its last error line, marker stripped) on the kept CIF and options
    file, when it writes no deck."""
    from mace.codes.crystal import handoff_in
    ref = tmp_path / ("ref-" + job.name)
    cif, out = ref / "cif", ref / "out"
    cif.mkdir(parents=True)
    out.mkdir()
    shutil.copyfile(job / "x.handoff" / "x.cif", cif / "x.cif")
    env = mace_env(ref, MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG=str(ref / "site.toml"))
    r = run_mace("convert", "--batch", "--options-file", job / "x.handoff" / handoff_in.OPTIONS_FILE,
                 "--cif-dir", cif, "--output-dir", out, cwd=ref, env=env, timeout=300)
    assert r.returncode == 1 and not list(out.glob("*.d12"))
    errors = [ln for ln in r.stderr.splitlines() if ln.startswith(("[ERROR] ", "✗ "))]
    assert errors[-1].endswith("No D12 file was written for the 1 CIF file(s) in %s." % cif)
    return errors[-2].split(" ", 1)[1]


def geometry(deck_text):
    """(dimensionality keyword, group, cell record, atoms [(Z, x, y, z)]) of a deck, read from its lines."""
    lines = [ln.strip() for ln in deck_text.splitlines()]
    i = next(k for k, ln in enumerate(lines) if k and ln in ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE"))
    kind = lines[i]
    j = i + 1
    if kind == "CRYSTAL":
        j += 1                                          # IFLAG IFHR IFSO
    group = int(lines[j].split()[0])
    j += 1
    cell = None
    if kind != "MOLECULE":
        cell = [float(x) for x in lines[j].split()]
        j += 1
    n = int(lines[j])
    atoms = [(int(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in (lines[j + 1 + k].split() for k in range(n))]
    return kind, group, cell, atoms


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def _sub(u, v):
    return [a - b for a, b in zip(u, v)]


def _add(*vs):
    return [sum(x) for x in zip(*vs)]


# --- the CIF checked apart from the writer (CRT-W21 X-m6) -------------------------------------------------------

def _symops(cif_text):
    """The ``_space_group_symop_operation_xyz`` rows as (rotation, translation)."""
    rows, take = [], False
    for line in cif_text.splitlines():
        s = line.strip()
        if s == "_space_group_symop_operation_xyz":
            take = True
            continue
        if take:
            if not s.startswith("'"):
                break
            rows.append(s.strip("'"))
    ops = []
    for row in rows:
        rot, trans = [], []
        for part in row.split(","):
            r = [0, 0, 0]
            t = 0.0
            for sign, num, var in re.findall(r"([+-]?)(\d+(?:/\d+)?\*?)?([xyz]?)", part.replace(" ", "")):
                if not num and not var:
                    continue
                k = -1.0 if sign == "-" else 1.0
                if var:
                    r["xyz".index(var)] = int(k * (float(num.rstrip("*")) if num else 1.0))
                else:
                    a, _, b = num.partition("/")
                    t += k * float(a) / float(b or 1)
            rot.append(r)
            trans.append(t)
        ops.append((rot, trans))
    return ops


def _cell_rows(a, b, c, alpha, beta, gamma):
    al, be, ga = (math.radians(x) for x in (alpha, beta, gamma))
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    return [[a, 0.0, 0.0], [b * math.cos(ga), b * math.sin(ga), 0.0], [cx, cy, math.sqrt(c * c - cx * cx - cy * cy)]]


def _signatures(numbers, positions, rows, periodic, radius=3.0):
    """Per atom: (Z, the sorted distances to every other atom within ``radius`` Å, as (Z', d) pairs); images only
    along the periodic rows."""
    rng = [range(-3, 4) if p else range(0, 1) for p in periodic]
    out = []
    for i, (zi, pi) in enumerate(zip(numbers, positions)):
        near = []
        for na in rng[0]:
            for nb in rng[1]:
                for nc in rng[2]:
                    shift = [na * rows[0][k] + nb * rows[1][k] + nc * rows[2][k] for k in range(3)]
                    for j, (zj, pj) in enumerate(zip(numbers, positions)):
                        if i == j and na == nb == nc == 0:
                            continue
                        d = _norm(_sub(_add(pj, shift), pi))
                        if d <= radius:
                            near.append((zj, d))
        out.append((zi, sorted(near)))
    return sorted(out, key=lambda s: (s[0], [round(d, 3) for _, d in s[1]]))


def assert_cif_is_the_structure(cif_path, structure, tol=1e-4):
    """NewCifToD12's own reader on the CIF, its atom records expanded by the CIF's symmetry rows, gives the
    structure: the same atoms per cell volume (area, length, count) and, atom by atom, the same neighbors within
    3 Å (Z and distance to ``tol`` Å), so the CIF is the structure up to a rigid motion (V2: the QE structure, not
    the writer)."""
    from mace.codes.crystal.d12.NewCifToD12 import parse_cif
    data = parse_cif(str(cif_path), interactive=False)
    rows = _cell_rows(data["a"], data["b"], data["c"], data["alpha"], data["beta"], data["gamma"])
    from mace.codes.crystal.d12.d12_constants import SYMBOL_TO_NUMBER
    full = []
    for sym, frac in zip(data["cif_atom_symbols"], data["cif_atom_positions"]):
        for rot, trans in _symops(Path(cif_path).read_text()):
            p = [(sum(rot[r][k] * frac[k] for k in range(3)) + trans[r]) % 1.0 for r in range(3)]
            if not any(all(abs(((p[k] - q[k] + 0.5) % 1.0) - 0.5) < 1e-6 for k in range(3)) for _, q in full):
                full.append((SYMBOL_TO_NUMBER[sym], p))
    pbc = structure.pbc
    cart = [[sum(f[k] * rows[k][x] for k in range(3)) for x in range(3)] for _, f in full]
    cif_sig = _signatures([z for z, _ in full], cart, rows, (True, True, True))
    lattice = [list(v) if v is not None else [0.0, 0.0, 0.0] for v in structure.lattice]
    qe_sig = _signatures(list(structure.numbers), [list(p) for p in structure.positions], lattice, pbc)
    d = sum(pbc)
    measure = {3: lambda r: abs(_det(r)), 2: lambda r: _norm(_cross(r[0], r[1])), 1: lambda r: _norm(r[0]),
               0: lambda r: 1.0}[d]
    per_cif = len(full) / measure(rows)
    per_qe = structure.n_sites / measure(lattice)
    assert abs(per_cif - per_qe) <= 1e-6 * per_qe, (len(full), per_cif, per_qe)
    scale = len(full) // structure.n_sites
    assert scale * structure.n_sites == len(full)
    expanded_qe = sorted(qe_sig * scale, key=lambda s: (s[0], [round(x, 3) for _, x in s[1]]))
    assert len(expanded_qe) == len(cif_sig)
    for (za, na), (zb, nb) in zip(cif_sig, expanded_qe):
        assert za == zb and len(na) == len(nb), (za, zb, len(na), len(nb))
        for (z1, d1), (z2, d2) in zip(na, nb):
            assert z1 == z2 and abs(d1 - d2) <= tol, (z1, z2, d1, d2)


def _det(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


# ================================================================================================================
# (1) Deck equality for QE parents, 3D/2D/1D/0D, and the deck against the QE fixtures
# ================================================================================================================

# fid: (periodicity sidecar, first block keyword, group, atoms written)
#  F04 diamond relax: spglib on the final structure gives Imma (74) at 1e-5 Å and Fd-3m (227) at 1e-3 Å (step 0,
#      CRT-P1-1 M3; ``F04_diamond_relax.pwo:96`` "4 Sym. Ops. (no inversion) found" is the input's FFT-filtered
#      count, never a group order); Imma's conventional cell holds 4 C on one 4e site: 1 atom written (hand)
#  F08a hBN relax 2D: P3m1 (156) at 1e-5 Å, the input's group (``F08a_hbn_relax_2d.pwo:109`` "6 Sym. Ops. (no
#      inversion) found" = P3m1's 6 operations); NewCifToD12 maps it to its layer group, B and N on 1-fold sites
#  F24 polyacetylene 1D (the sidecar a MACE run keeps: periodicity 1): 4 atoms (``.pwi`` nat 4); by hand from
#      ``F24_polyacetylene_v20.pwo:106-109`` the two C and the two H are each other's images through one point (x
#      0.2407 alat), while z differs by up to 3e-5 alat (7e-5 Å) across the chain's plane: only the inversion is
#      exact, rod group 2 (P -1); chains are written in rod group 1 by default (low_dim_symmetry NONE): 4 atoms
#  F26 EC 0D: MOLECULE in point group 1 (NewCifToD12 writes every molecule in C1), 10 atoms (``.pwi:12`` nat = 10)
QE_CASES = {"F04_diamond_relax": (None, "CRYSTAL", 74, 1), "F08a_hbn_relax_2d": (None, "SLAB", None, 2),
            "F24_polyacetylene_v20": (1, "POLYMER", 1, 4), "F26_ec_mt_vac20": (None, "MOLECULE", 1, 10)}


@pytest.mark.parametrize("fid", sorted(QE_CASES))
def test_a_qe_structure_gives_the_deck_mace_convert_writes(fid, tmp_path):
    _needs_deck_stack()
    periodicity, keyword, group, n_atoms = QE_CASES[fid]
    s = qe_parent(fid, tmp_path, periodicity=periodicity)
    job = tmp_path / "job"
    deck = write_crystal(s, job)
    text = deck.read_text()
    assert text == reference_deck(job, tmp_path)
    assert sorted(p.name for p in job.iterdir()) == ["x.d12", "x.handoff"]
    assert sorted(p.name for p in (job / "x.handoff").iterdir()) == ["cif2d12.log", "cif2d12_options.json",
                                                                     "x.cif"]
    kind, got_group, cell, atoms = geometry(text)
    assert kind == keyword and len(atoms) == n_atoms
    if group is not None:
        assert got_group == group
    assert "ATOMSPIN" not in text                       # moments below 0.01 μB (XML SiteMagnetization ~1e-6)
    assert_cif_is_the_structure(job / "x.handoff" / "x.cif", s)


def test_the_diamond_deck_cell_is_the_qe_final_cell(tmp_path):
    """F04's XML final cell (``output/atomic_structure/cell``: fcc primitive rows (0, 3.370137570657599, ...) bohr,
    a_fcc = 2 × 3.370137570657599 bohr = 3.5668 Å); Imma's conventional cell on it: a = b = a_fcc / √2 (the
    primitive vector's length), c = a_fcc (hand)."""
    _needs_deck_stack()
    s = qe_parent("F04_diamond_relax", tmp_path)
    rows = xml_cell(qe_xml("F04_diamond_relax", tmp_path / "x"))
    a_fcc = 2.0 * rows[0][1]
    _, group, cell, atoms = geometry(write_crystal(s, tmp_path / "job").read_text())
    assert group == 74
    assert abs(cell[0] - a_fcc / math.sqrt(2.0)) <= 1e-5 and abs(cell[1] - a_fcc / math.sqrt(2.0)) <= 1e-5
    assert abs(cell[2] - a_fcc) <= 1e-5
    assert len(atoms) == 1 and atoms[0][0] == 6


def test_the_hbn_and_polyacetylene_cells_are_the_qe_final_cells(tmp_path):
    """hBN: a = |a1| of F08a's XML cell (4.731874216062929 bohr = 2.504 Å). Polyacetylene: an scf run without XML
    and without a stdout geometry block, so its final structure is the header geometry: ``F24_polyacetylene_v20.pwo:46``
    "lattice parameter (alat) = 4.6474 a.u." and ``:64`` "a(1) = ( 1.000000 0.000000 0.000000 )", a = 4.6474 bohr
    (hand: 2.459298 Å)."""
    _needs_deck_stack()
    rows = xml_cell(qe_xml("F08a_hbn_relax_2d", tmp_path / "x"))
    _, _, cell, _ = geometry(write_crystal(qe_parent("F08a_hbn_relax_2d", tmp_path), tmp_path / "a").read_text())
    assert abs(cell[0] - _norm(rows[0])) <= 1e-5
    _, _, cell, _ = geometry(write_crystal(qe_parent("F24_polyacetylene_v20", tmp_path / "p", periodicity=1),
                                           tmp_path / "b").read_text())
    assert abs(cell[0] - 4.6474 * BOHR) <= 1e-5


def test_prepare_writes_only_the_cif_into_its_folder(tmp_path):
    _needs_deck_stack()
    from mace.codes.crystal import handoff_in
    s = qe_parent("F08a_hbn_relax_2d", tmp_path / "src")
    folder = tmp_path / "out" / "x.handoff"
    before = set(tmp_path.rglob("*"))
    p = handoff_in.prepare(crystal_calc(), s, folder)
    assert sorted(x.name for x in folder.iterdir()) == ["structure.cif"]
    assert sorted(x for x in tmp_path.rglob("*") if x not in before and folder not in x.parents) == \
        sorted([tmp_path / "out", folder])
    assert p.cif_text == (folder / "structure.cif").read_text()
    assert p.space_group["number"] == 156 and p.space_group["cif"] == "input_group"
    assert p.options["dimensionality"] == "SLAB" and p.options["symmetry_handling"] == "CIF"
    assert p.options["write_only_unique"] is True and p.options["symmetry_tolerance"] == 1e-5


# ================================================================================================================
# (2) A LAMMPS parent: a folded OPT final and one MD frame
# ================================================================================================================

def test_a_lammps_structure_gives_the_deck_mace_convert_writes(tmp_path):
    """``h3-diamond-opt``: the folded final of a 2-atom diamond cell, Fd-3m (227) at both tolerances (spglib, step
    0): one C written. ``h5-diamond-md`` frame 1: a thermal frame of the 5 × 5 × 5 supercell, P1, all 250 atoms
    (the dump's "ITEM: NUMBER OF ATOMS" 250, 2 × 125 copies). No moments, so no ATOMSPIN."""
    _needs_deck_stack()
    from mace.codes.lammps import read
    final = read.final_structure(assemble_lammps("h3-diamond-opt", tmp_path / "h3"))
    run = RunHandle(material_id="m", code="lammps", work_dir=str(tmp_path / "h5"), job_name="job")
    assemble_lammps("h5-diamond-md", tmp_path / "h5")
    frame = read.frame(run, 1)
    dump = (tmp_path / "h5" / "job.lammpstrj").read_text().splitlines()
    n_dump = int(dump[dump.index("ITEM: NUMBER OF ATOMS") + 1])
    for tag, s, group, n in (("opt", final, 227, 1), ("md", frame, 1, n_dump)):
        child = structure_for_child(s, child_code="crystal", parent_code="lammps")
        job = tmp_path / ("job-" + tag)
        text = write_crystal(child, job).read_text()
        assert text == reference_deck(job, tmp_path)
        kind, got, _, atoms = geometry(text)
        assert (kind, got, len(atoms)) == ("CRYSTAL", group, n) and "ATOMSPIN" not in text
    assert n_dump == 250


# ================================================================================================================
# (3) Dimensionality from pbc; the slab's z without a vacuum term
# ================================================================================================================

def test_the_first_block_keyword_comes_from_pbc():
    from mace.codes.crystal import handoff_in
    for pbc, word in (((True, True, True), "CRYSTAL"), ((True, True, False), "SLAB"), ((True, False, False), "POLYMER"),
                      ((False, False, False), "MOLECULE")):
        assert handoff_in._DIMENSIONALITY[sum(pbc)] == word
        assert pbc in handoff_in._CANONICAL_PBC


def test_the_slab_z_is_the_structure_s_own(tmp_path):
    """F08a's XML z: B 1.894451223022199e1 bohr = 10.025004 Å, N 1.894449656852468e1 bohr = 10.024996 Å (flat to
    8.3e-6 Å). At the default symmetry_tolerance 1e-5 Å the group is P3m1, which has no z-reversing operation, so
    NewCifToD12 writes z as the structure's own Cartesian value (``slab_cartesian_z``: c × fraction, the layer
    kept whole); with no vacuum term (I3). At 1e-3 Å (any tolerance >= 2e-5 Å) it is P-6m2, whose σh is z-reversing:
    z is then measured from the plane (manual p. 21), and both atoms sit on it (|z - z_plane| = 4.1e-6 Å before
    spglib places them on it)."""
    _needs_deck_stack()
    pos = xml_positions(qe_xml("F08a_hbn_relax_2d", tmp_path / "x"))
    s = qe_parent("F08a_hbn_relax_2d", tmp_path)
    _, _, _, atoms = geometry(write_crystal(s, tmp_path / "a").read_text())
    assert [z for z, *_ in atoms] == [5, 7]
    for (_, _, _, z), p in zip(atoms, pos):
        assert abs(z - p[2]) <= 1e-6
    # at 1e-3 Å the CIF is P-6m2 (187), layer group 78 (manual Appendix A.2), whose mirror fixes the z origin: the
    # slab sits on it, so the hand-off names the group (R456-E-10; class K1-SLAB78: before, the converter's automatic
    # map refused it) and the deck is mace convert's on the kept CIF and options file
    loose = crystal_calc(overrides={"symmetry_tolerance": 1e-3})
    text = write_crystal(s, tmp_path / "b", loose).read_text()
    assert text == reference_deck(tmp_path / "b", tmp_path)
    kind, group, cell, atoms = geometry(text)
    # by hand: SLAB 78, two atoms, both on the plane; a = |a1| of F08a's XML cell, 2.504 Å (the cell test below)
    assert (kind, group, [z for z, *_ in atoms], [round(a[3], 6) for a in atoms]) == ("SLAB", 78, [5, 7], [0.0, 0.0])
    rows = xml_cell(qe_xml("F08a_hbn_relax_2d", tmp_path / "x2"))
    assert f"{cell[0]:.8f}" == f"{_norm(rows[0]):.8f}"
    # the example suite's hBN slab deck CRYSTAL23 ran (examples/suite/3-slab-2d/hBN/OPT/hBN_opt.d12): the same group
    # and the same geometry block, line for line (SLAB / 78 / 2.50400000 / 2 / B 1/3 2/3 0 / N 2/3 1/3 0)
    suite = (REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "hBN" / "OPT" / "hBN_opt.d12").read_text()
    assert text.splitlines()[1:7] == suite.splitlines()[1:7]


# ================================================================================================================
# (4) The symmetry warning
# ================================================================================================================

def test_a_dropped_symmetry_is_noted_never_silent(tmp_path):
    """spglib on the QE finals (step 0): F04 Imma (74) at 1e-5 Å, Fd-3m (227) at 1e-3 Å; F08a P3m1 (156), P-6m2
    (187); F11 on (Z, moment sign) R-3m (166) at both."""
    _needs_deck_stack()
    from mace.codes.crystal import handoff_in
    p = handoff_in.prepare(crystal_calc(), qe_parent("F04_diamond_relax", tmp_path / "s"), tmp_path / "a")
    assert p.notes == ("the CRYSTAL deck uses space group Imma (74) at the symmetry tolerance 1e-5 Å; at 1e-3 Å the "
                       "structure has Fd-3m (227): set symmetry_tolerance to keep it",)
    assert (p.space_group["number"], p.space_group["tolerance"]) == (74, 1e-5)
    p = handoff_in.prepare(crystal_calc(), qe_parent("F08a_hbn_relax_2d", tmp_path / "s"), tmp_path / "b")
    # P-6m2 (187) is layer group 78 (CRYSTAL23 manual Appendix A.2), whose mirror fixes z: cif2d12 maps it only when
    # it is named, so the advice names it (REV-P1-A 14: tolerance alone is refused)
    assert p.notes == ("the CRYSTAL deck uses space group P3m1 (156) at the symmetry tolerance 1e-5 Å; at 1e-3 Å the "
                       "structure has P-6m2 (187): set symmetry_tolerance and layer_group 78 to keep it",)
    raised = crystal_calc(overrides={"symmetry_tolerance": 1e-3})
    p = handoff_in.prepare(raised, qe_parent("F04_diamond_relax", tmp_path / "s"), tmp_path / "c")
    assert p.notes == () and p.space_group["number"] == 227
    p = handoff_in.prepare(crystal_calc(), qe_parent("F11_nio_afm_741", tmp_path / "s"), tmp_path / "d")
    assert p.notes == () and p.space_group["number"] == 166


# ================================================================================================================
# (5) ATOMSPIN on NiO
# ================================================================================================================

def _nio_deck(tmp_path):
    return write_crystal(qe_parent("F11_nio_afm_741", tmp_path), tmp_path / "job")


def test_the_nio_deck_keeps_the_afm_group_and_its_spin_pattern(tmp_path):
    """``F11_nio_afm_741.pwo:123`` "12 Sym. Ops., with inversion, found" for the AFM-II cell (D3d: R-3m, 166), not
    rocksalt's Fm-3m (225, by element). The XML moments ``SiteMagnetization`` atom 1 Ni 1.380587435316721, atom 2
    Ni -1.380575818205642, O -5.7e-6 (``.pwo:214-218``): Ni up, Ni down, O none. The deck lists Ni (up), Ni (down),
    O in that order (hexagonal axes); CRYSTAL generates the 4-atom rhombohedral cell, each asymmetric atom then its
    copies (``CsPbI3_soc.out``: "1 T", "2 T", "3 F"): Ni 1, Ni 2, O 3-4 (multiplicities 1, 1, 2: 3, 3 and 6 sites
    of the hexagonal cell over its 3 lattice points). Manual p. 99: ``NA``, then ``LA LS`` pairs, only the Ni
    listed as in its NiO example (spin 1 -1 for an antiferromagnetic start)."""
    _needs_deck_stack()
    text = _nio_deck(tmp_path).read_text()
    kind, group, cell, atoms = geometry(text)
    assert (kind, group) == ("CRYSTAL", 166) and [z for z, *_ in atoms] == [28, 28, 8]
    rows = xml_cell(qe_xml("F11_nio_afm_741", tmp_path / "x"))
    # hexagonal axes of the rhombohedral cell (hand): a = |a1 - a2|, c = |a1 + a2 + a3|
    assert abs(cell[0] - _norm(_sub(rows[0], rows[1]))) <= 1e-5 and abs(cell[1] - _norm(_add(*rows))) <= 1e-5
    lines = text.splitlines()
    k = lines.index("ATOMSPIN")
    assert lines[k:k + 3] == ["ATOMSPIN", "2", "1 1 2 -1"]
    assert lines[k + 3] == "END" and lines[-1] == "END" and k + 3 == len(lines) - 1
    assert text == reference_deck(tmp_path / "job", tmp_path).replace("PPAN\nEND\n", "PPAN\nATOMSPIN\n2\n1 1 2 -1\nEND\n")


def test_the_nio_deck_is_the_one_crystal23_ran(tmp_path):
    _needs_deck_stack()
    committed = HANDOFF / "nio_afm.d12"
    # the run's deck was titled by the hand-off CIF's old name; R456-E-2 titles it by the job (here "x"): the one line
    # that differs, a title entering no calculation (class K1-TITLE), written by hand so the rule is pinned once
    run, got = committed.read_text().split("\n"), _nio_deck(tmp_path).read_text().split("\n")
    title = ("structure_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2", "x_CRYSTAL_SP_symm_HSE06-D3_POB-TZVP-REV2")
    assert len(run) == len(got) and [(i, a, b) for i, (a, b) in enumerate(zip(run, got)) if a != b] == [(0,) + title]


def _testgeom_atoms():
    """The atom list of the committed TESTGEOM output: (label, T/F, Z) per generated atom."""
    out = HANDOFF / "nio_afm_testgeom.out"
    rows = re.findall(r"^\s*(\d+)\s+([TF])\s+(\d+)\s+([A-Z]{1,2})\b", out.read_text(), flags=re.M)
    assert rows, "no atom list in %s" % out
    first = {}
    for label, tf, z, _ in rows:
        first.setdefault(int(label), (tf, int(z) % 100))
    return first


def test_the_atomspin_labels_are_the_ni_atoms_crystal23_generated(tmp_path):
    """The labels ATOMSPIN gives (1 up, 2 down) are the two Ni atoms of the cell CRYSTAL23 generated from the deck,
    each an asymmetric-unit atom (T), and the O atoms are 3 (T) and 4 (F): the order rule of the atomspin module."""
    atoms = _testgeom_atoms()
    assert atoms == {1: ("T", 28), 2: ("T", 28), 3: ("T", 8), 4: ("F", 8)}


def test_the_scf_starts_without_the_new_symmetry_stop():
    """Manual p. 99: "If the spin pattern does not correspond to the symmetry, the program prints information on
    the new symmetry, and then stops"; the committed SCF start of the deck reaches its first SCF cycle."""
    out = HANDOFF / "nio_afm_scf_start.out"
    text = out.read_text()
    assert re.search(r"^ CYC\s+0\b", text, flags=re.M), "no first SCF cycle line"
    assert "NEW SYMMETRY" not in text.upper() and "ERROR" not in text.upper()
    # CRYSTAL23's echo of the record (atom, Z, spin): Ni 1 up, Ni 2 down, O 0, the pattern of the QE moments
    lines = text.splitlines()
    k = lines.index(" ATOMIC SPINS SET TO (ATOM, AT. N., SPIN)")
    assert lines[k + 1].split() == ["1", "28", "1", "2", "28-1", "3", "8", "0", "4", "8", "0"]
    assert "TYPE OF CALCULATION :  UNRESTRICTED OPEN SHELL" in text


def test_the_committed_crystal23_files_match_their_readme():
    import hashlib
    readme = HANDOFF / "README.md"
    text = readme.read_text()
    total = 0
    for name in ("nio_afm.d12", "nio_afm_testgeom.out", "nio_afm_scf_start.out"):
        data = (HANDOFF / name).read_bytes()
        total += len(data)
        assert hashlib.sha256(data).hexdigest() in text, name
    assert total <= 100_000


# ================================================================================================================
# (6) No ATOMSPIN
# ================================================================================================================

def test_no_atomspin_without_moments_spin_or_a_foreign_parent(tmp_path):
    """Moments below 0.01 μB (QE.md Q6's threshold; an edited NiO with each moment × 0.005, |m| <= 0.0069 μB), a
    closed-shell child, and a CRYSTAL parent (its provenance ``code``) give none."""
    import dataclasses
    _needs_deck_stack()
    s = qe_parent("F11_nio_afm_741", tmp_path / "src")
    small = dataclasses.replace(s, magmoms=tuple(m * 0.005 for m in s.magmoms))
    assert max(abs(m) for m in small.magmoms) < 0.01
    crystal_parent = dataclasses.replace(s, provenance=(("code", "crystal"),))
    for tag, structure, calc in (("small", small, crystal_calc()),
                                 ("closed", s, crystal_calc(overrides={"is_spin_polarized": False})),
                                 ("crystal", crystal_parent, crystal_calc())):
        text = write_crystal(structure, tmp_path / tag, calc).read_text()
        assert "ATOMSPIN" not in text, tag
        kind, group, _, _ = geometry(text)
        # without the moment's sign in the type, spglib finds rocksalt on the element types: Fm-3m (225)
        assert group == 225, tag
    closed = write_crystal(s, tmp_path / "c2", crystal_calc(overrides={"is_spin_polarized": False})).read_text()
    assert "SPIN" not in closed.splitlines()


def test_the_engine_step_branch_is_unchanged(tmp_path):
    from mace.codes.crystal.calculations.engine_writers import EngineStep

    class Writers:
        def write(self, step):
            return "calc-7"

        def restart(self, kind, *args):
            return (kind, args) == ("guessp", (1, 2))

    b = codes.get("crystal")
    step = EngineStep("numbered", "x", "SP")
    assert b.write_input(step, tmp_path, writers=Writers()) == "calc-7"
    assert b.stage_restart(step, None, tmp_path, "job", writers=Writers(), args=(1, 2)) is True
    assert list(tmp_path.iterdir()) == []


# ================================================================================================================
# (7) add_atomspin with GUESSP and SPINLOCK
# ================================================================================================================

DECK_TAIL = "SHRINK\n12 24\nSCFDIR\n%sPPAN\nEND\n"


def test_atomspin_refuses_guessp_and_keeps_spinlock():
    from mace.codes.crystal import atomspin
    from mace.workflow import guessp_chain
    pairs = [(1, 1), (2, -1), (3, 0), (4, 0)]
    with pytest.raises(ValueError) as err:
        atomspin.add_atomspin("title\nCRYSTAL\n" + DECK_TAIL % "GUESSP\n", pairs)
    # the reason guessp_chain gives a GUESSP restart of a deck that holds ATOMSPIN (manual p. 98: "it does not work
    # with GUESSP")
    assert str(err.value) == atomspin.GUESSP_REFUSED == guessp_chain.refusal("", "ATOMSPIN\n")
    # manual p. 99: "the atomic spins must be set even for the ferromagnetic solution" with SPINLOCK: both kept
    locked = atomspin.add_atomspin("title\nCRYSTAL\n" + DECK_TAIL % "SPINLOCK\n2 30\n", pairs)
    assert locked.endswith("SPINLOCK\n2 30\nPPAN\nATOMSPIN\n2\n1 1 2 -1\nEND\n")
    assert atomspin.atomspin_lines([(1, 0), (2, 0)]) == [] and atomspin.add_atomspin("x\nEND\n", [(1, 0)]) == "x\nEND\n"
    # one block of labels per asymmetric atom, in the deck's order (CsPbI3_soc.out: 1 T PB, 2 T I, 3 F I, 4 F I, 5 T CS)
    assert atomspin.labels([1, 3, 1], [1, -1, 0]) == [(1, 1), (2, -1), (3, -1), (4, -1)]
    with pytest.raises(ValueError):
        atomspin.add_atomspin("title\nCRYSTAL\nATOMSPIN\n1\n1 1\nEND\n", pairs)


# ================================================================================================================
# (8) The user's functional and dispersion win when the step set them (MIXED §2.2a, X-M1)
# ================================================================================================================

def _functional_line(text):
    lines = text.splitlines()
    return lines[lines.index("SPIN") + 1] if "SPIN" in lines else lines[lines.index("DFT") + 1]


def test_the_step_s_functional_and_dispersion_win_only_when_set(tmp_path):
    _needs_deck_stack()
    s = qe_parent("F04_diamond_relax", tmp_path / "src")
    pbe0 = {"dft_functional": "PBE0", "functional": "PBE0"}
    cases = (("set", dict(method_set=True, overrides=pbe0), "PBE0-D3"),      # calc.method HSE06-D3, the ladder's
             ("unset", dict(overrides=pbe0), "HSE06-D3"),
             ("d-set", dict(dispersion_set=True, overrides={"use_dispersion": False}), "HSE06"),
             ("d-unset", dict(overrides={"use_dispersion": False}), "HSE06-D3"))
    for tag, settings, line in cases:
        assert _functional_line(write_crystal(s, tmp_path / tag, crystal_calc(**settings)).read_text()) == line, tag


def test_a_3c_and_an_hf_method_map_as_the_stored_options_do(tmp_path):
    """UX-CRY (dependency 7): an HF 3c pick stores method "HF" with its name, a DFT 3c "DFT" with its functional; a
    3c composite carries its own dispersion (no -D3) and its defining basis (``basis_requirements``)."""
    from mace.codes.crystal import handoff_in
    from mace.methods import dft
    o = handoff_in.options_for(crystal_calc(dft.descriptor("HSESOL3C")), "CRYSTAL")
    assert (o["method"], o["dft_functional"], o["use_dispersion"]) == ("DFT", "HSESOL3C", False)
    o = handoff_in.options_for(crystal_calc(dft.descriptor("HF3C")), "CRYSTAL")
    assert (o["method"], o["hf_method"]) == ("HF", "HF3C") and "dft_functional" not in o and "functional" not in o
    plain = MethodDescriptor("hf", "HF")
    o = handoff_in.options_for(crystal_calc(plain), "CRYSTAL")
    assert o["method"] == "HF" and "hf_method" not in o               # cif2d12's own default applies (H1)
    o = handoff_in.options_for(crystal_calc(plain, overrides={"hf_method": "UHF"}, method_set=True), "CRYSTAL")
    assert o["hf_method"] == "UHF"
    with pytest.raises(RefusedError) as err:                      # CODES B3 (tests/test_code_conformance.py)
        handoff_in.options_for(crystal_calc(calc_type="BAND"), "CRYSTAL")
    assert [r.reason for r in err.value.refusals] == [handoff_in.KIND_REFUSED.format(kind="BAND")]


# ================================================================================================================
# (9) B4: a restart from another code is refused; the input of anything but a CalculationSpec too
# ================================================================================================================

def test_stage_restart_refuses_a_foreign_parent(tmp_path):
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    b = codes.get("crystal")
    qe_run = RunHandle(material_id="m", code="qe", work_dir=str(tmp_path), job_name="p")
    with pytest.raises(RefusedError) as err:
        b.stage_restart(crystal_calc(), qe_run, tmp_path, "x")
    (r,) = err.value.refusals
    assert r.reason == RESTART_NEEDS_SAME_CODE.format(kind="SP", child=codes.entry("crystal").label,
                                                      parent=codes.entry("qe").label)
    assert (r.axis, r.value, r.code, r.category) == ("source", "qe", "crystal", "handoff")
    assert codes.entry("crystal").label == "CRYSTAL"
    crystal_run = RunHandle(material_id="m", code="crystal", work_dir=str(tmp_path), job_name="p")
    assert b.stage_restart(crystal_calc(), crystal_run, tmp_path, "x") is None
    with pytest.raises(ValueError, match="stage_restart takes an EngineStep with writers, or a CalculationSpec"):
        b.stage_restart(None, crystal_run, tmp_path, "x")
    with pytest.raises(ValueError, match="write_input takes an EngineStep with writers, or a CalculationSpec"):
        b.write_input(None, tmp_path, job_name="x")
    with pytest.raises(ValueError, match="needs a structure"):
        b.write_input(crystal_calc(), tmp_path, job_name="x")
    assert list(tmp_path.iterdir()) == []


# ================================================================================================================
# (10) The k mesh handed from a CRYSTAL parent, re-mapped onto the cell QE writes (MIXED §2.4 item 3, QE.md Q5)
# ================================================================================================================

Z_VALENCE = {"H": 1, "B": 3, "C": 4, "N": 5, "O": 6, "Ni": 18}       # test data for synthetic UPFs, not physics


@pytest.fixture
def qe_pseudo(tmp_path, monkeypatch):
    """Synthetic UPFs named as the PseudoDojo files in a user folder, named in a site file (as
    ``tests/test_codes_qe_write.py`` does, PQ-D §1.6)."""
    folder = tmp_path / "pseudo"
    folder.mkdir()
    for el, z in Z_VALENCE.items():
        (folder / ("%s_std.upf" % el)).write_text(
            '<UPF version="2.0.1">\n<PP_INFO>synthetic test data for MACE</PP_INFO>\n<PP_HEADER\n   element="%s"\n'
            '   pseudo_type="NC"\n   functional="PBE"\n   z_valence="%8.2f"\n/>\n</UPF>\n' % (el, z), encoding="utf-8")
    site = tmp_path / "site.toml"
    site.write_text('[qe]\npseudo_dir = "%s"\ndefault_pseudo_family = "user"\n' % folder, encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    return folder


def qe_calc(grid, origin, handed=None, values=None):
    """A QE SP calculation as a caller builds it (validated without a structure), its ``kmesh.grid`` entry given
    with ``origin``; ``handed`` is ``settings["handoff"]["kmesh"]`` (PX-D: ``verdict.kmesh.to_dict()``)."""
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    specs = schema.specs_for(sel)
    vals = {"method.functional": "PBE", "method.dispersion": "none", "qe.ecutwfc": 60.0, **(values or {})}
    resolved, refusals = schema.validate_with_origins(specs, vals, sel, draw_seed=True)
    assert not refusals, refusals
    options = json.loads(json.dumps(schema._thaw(schema.provenance_settings(resolved, specs)["options"])))
    options["kmesh.grid"] = {"value": list(grid), "origin": origin, "note": "from the parent"}
    settings = {"options": options}
    if handed is not None:
        settings["handoff"] = {"kmesh": handed}
    return CalculationSpec(method=MethodDescriptor("dft", "PBE", rung="GGA"), calc_type="SP", code="qe",
                           settings=settings)


def write_qe(calc, structure, folder):
    from mace.codes.qe import write
    folder.mkdir(parents=True, exist_ok=True)
    paths = write.write_input(codes.get("qe"), calc, folder, structure=structure, parent=None, job_name="job")
    return paths[0].read_text(), json.loads(paths[1].read_text())["run"]


def _kpoints(pwi):
    lines = pwi.splitlines()
    return tuple(int(x) for x in lines[lines.index("K_POINTS automatic") + 1].split()[:3])


def _written_cell(pwi):
    lines = pwi.splitlines()
    k = lines.index("CELL_PARAMETERS angstrom")
    return [[float(x) for x in lines[k + i].split()] for i in (1, 2, 3)]


def _reciprocal_lengths(rows):
    v = _det(rows)
    return [2.0 * math.pi * _norm(_cross(rows[(i + 1) % 3], rows[(i + 2) % 3])) / abs(v) for i in range(3)]


def test_a_handed_mesh_is_remapped_onto_the_written_cell_never_r44(tmp_path, qe_pseudo):
    """dia_opt.d12 (a CRYSTAL OPT deck) has SHRINK 12 24 on Fd-3m a = 3.55677029 Å; ``kmesh_of`` gives no cell for
    an F-centered deck (its cell is not primitive), so the parent mesh here is that grid on the deck's own fcc
    primitive vectors (0, a/2, a/2), ... (what ``kmesh_of`` gives a primitive-cell deck). Its spacing (hand):
    |b| = 2π√3/a = 3.059741 1/Å over 12 = 0.254978 1/Å. ``map_kmesh`` onto F04's final cell (XML a_fcc = 3.5668 Å):
    |b| = 3.051094, ceil(3.051094/0.254978) = 12: 12 12 12 handed (map_intent's mesh, PX-A). QE writes F04's
    Imma primitive cell (spglib at qe.symprec 1e-5 Å, QE.md Q3), read from the written CELL_PARAMETERS card:
    n_i = ceil(|b_i|/0.254978) = 12 12 14 (|b_1| = |b_2| = 3.05110, |b_3| = 3.52317, hand from the card). Its
    operations mix the three vectors (the R44 case below names 1, 2, 3), so the mapped grid is raised to 14 14 14
    with symmetric_scf_grid's note, never refused; typed by the user, 12 12 14 is R44 as before."""
    _needs_deck_stack()
    from mace.codes.crystal.backend import CrystalBackend
    from mace.codes.qe import capabilities as caps
    from mace.core.kmesh import KMesh, map_kmesh
    deck = CrystalBackend().kmesh_of(REPO_ROOT / "tests" / "data" / "existing_calcs" / "dia_opt.d12")
    assert (deck.grid, deck.gilat, deck.cell) == ((12, 12, 12), 24, None)
    a = 3.55677029
    parent = KMesh(grid=deck.grid, shift=deck.shift, cell=((0.0, a / 2, a / 2), (a / 2, 0.0, a / 2), (a / 2, a / 2, 0.0)),
                   pbc=deck.pbc, gilat=deck.gilat, rule=deck.rule)
    s = codes.get("qe").final_structure(stage_qe("F04_diamond_relax", tmp_path))
    handed, notes = map_kmesh(parent, s.lattice, s.pbc)
    spacing = 2.0 * math.pi * math.sqrt(3.0) / a / 12
    assert abs(handed.spacing - spacing) <= 1e-9 and handed.grid == (12, 12, 12)
    pwi, run = write_qe(qe_calc(handed.grid, "parent-mapped", handed.to_dict()), s, tmp_path / "mapped")
    lengths = _reciprocal_lengths(_written_cell(pwi))
    by_hand = tuple(math.ceil(x / spacing) for x in lengths)
    assert by_hand == (12, 12, 14)
    assert _kpoints(pwi) == (14, 14, 14)
    k = run["kmesh"]
    assert k["rule"] == "mapped" and k["grid"] == [14, 14, 14]
    assert k["notes"][0] == ("k mesh 12×12×14 recomputed for the child's cell at the parent's spacing of 0.255 1/Å "
                             "(Γ-centered; the parent's was 12×12×12)")
    assert k["notes"][-1] == ("k mesh 14 14 14 on the written cell's vectors (the parent's grid, mapped to this cell, "
                              "was 12 12 14) so that the mesh keeps the cell's symmetry") and len(k["notes"]) == 2
    assert run["options"]["kmesh.grid"]["value"] == [14, 14, 14]
    assert run["options"]["kmesh.grid"]["origin"] == "parent-mapped"
    # without a handed mesh the mapped grid is only made symmetric
    pwi, run = write_qe(qe_calc((12, 12, 14), "parent-mapped"), s, tmp_path / "bare")
    assert _kpoints(pwi) == (14, 14, 14) and run["kmesh"]["rule"] == "mapped"
    # typed by the user: R44, unchanged
    with pytest.raises(RefusedError) as err:
        write_qe(qe_calc((12, 12, 14), "user"), s, tmp_path / "user")
    assert [r.reason for r in err.value.refusals] == [caps.R44.format(grid="12 12 14", vectors="1, 2, 3")]
    # a same-code QE parent keeps rule "parent" (and R44)
    pwi, run = write_qe(qe_calc((12, 12, 12), "parent"), s, tmp_path / "parent")
    assert run["kmesh"]["rule"] == "parent" and _kpoints(pwi) == (12, 12, 12)
    with pytest.raises(RefusedError):
        write_qe(qe_calc((12, 12, 14), "parent"), s, tmp_path / "parent14")


def test_a_handed_mesh_on_a_slab_and_a_chain(tmp_path, qe_pseudo):
    """hBN: ``tests/data/label_band/hbn_p1_slab.d12`` (a CRYSTAL SLAB deck, a = 2.5 Å, SHRINK 8 8) through
    ``kmesh_of``: 8 8 1 on its cell; spacing (hand) 4π/(√3 × 2.5) / 8 = 0.362760 1/Å; onto F08a's final cell
    (a = 2.504 Å): ceil(4π/(√3 × 2.504) / 0.362760) = ceil(7.98722) = 8: 8 8 1. QE writes the slab in its canonical
    frame (the same a and b), so the mesh is copied: 8 8 1, the third factor 1. Polyacetylene (1D): the CRYSTAL
    POLYMER deck of F24's own structure (written by this route) is the parent: same a, so its grid is copied: n 1 1."""
    _needs_deck_stack()
    from mace.codes.crystal.backend import CrystalBackend
    from mace.core.kmesh import map_kmesh
    slab = CrystalBackend().kmesh_of(REPO_ROOT / "tests" / "data" / "label_band" / "hbn_p1_slab.d12")
    assert slab.grid == (8, 8, 1) and slab.pbc == (True, True, False)
    s = codes.get("qe").final_structure(stage_qe("F08a_hbn_relax_2d", tmp_path))
    handed, _ = map_kmesh(slab, s.lattice, s.pbc)
    spacing = 4 * math.pi / (math.sqrt(3) * 2.5) / 8
    n = math.ceil(4 * math.pi / (math.sqrt(3) * 2.504) / spacing)
    assert n == 8 and handed.grid == (n, n, 1)
    pwi, run = write_qe(qe_calc(handed.grid, "parent-mapped", handed.to_dict()), s, tmp_path / "slab")
    assert _kpoints(pwi) == (8, 8, 1) and run["kmesh"]["rule"] == "mapped"
    assert run["kmesh"]["notes"] == ["k mesh 8×8×1 copied from the parent (same cell)"]
    chain = qe_parent("F24_polyacetylene_v20", tmp_path / "pa", periodicity=1)
    deck = write_crystal(chain, tmp_path / "pa-deck")
    parent = CrystalBackend().kmesh_of(deck)
    assert parent is not None and parent.pbc == (True, False, False) and parent.grid[1:] == (1, 1)
    handed, _ = map_kmesh(parent, chain.lattice, chain.pbc)
    pwi, run = write_qe(qe_calc(handed.grid, "parent-mapped", handed.to_dict()), chain, tmp_path / "chain")
    assert _kpoints(pwi) == (parent.grid[0], 1, 1) and run["kmesh"]["rule"] == "mapped"


# ================================================================================================================
# (11) Every new string passes the R-1 lint
# ================================================================================================================

def test_every_new_string_passes_lint_reason():
    from mace.codes.crystal import atomspin, handoff_in
    filled = [handoff_in.SYMMETRY_DROPPED.format(child="CRYSTAL", got="Imma (74)", tol="1e-5", loose="Fd-3m (227)"),
              handoff_in.FRAME_P1.format(child="CRYSTAL", group="Pmm2 (25)"),
              handoff_in.ATOMSPIN_P1.format(child="CRYSTAL", d=2),
              handoff_in.CIF_P1.format(child="CRYSTAL", reason="the atom count changed"),
              handoff_in.NO_DECK, handoff_in.ORDER_CHANGED, handoff_in.KIND_REFUSED.format(kind="BAND"), atomspin.GUESSP_REFUSED,
              "write_input with a CalculationSpec needs a structure",
              "write_input with a CalculationSpec needs a work_dir and a job_name",
              "write_input takes an EngineStep with writers, or a CalculationSpec",
              "stage_restart takes an EngineStep with writers, or a CalculationSpec"]
    for text in filled:
        assert lint_reason(text) == [], (text, lint_reason(text))


# ================================================================================================================
# (12) FIX-P1a: a dispersion form other than D3(BJ), the 2D advice, the 1D/0D note, FRAME_P1 and ATOMSPIN_P1
# ================================================================================================================

def _after_enddft(text, n):
    lines = text.splitlines()
    i = lines.index("ENDDFT")
    return lines[i + 1:i + 1 + n]


def test_a_non_bj_dispersion_form_reaches_the_deck(tmp_path):
    """A QE parent with D3(zero) or three-body D3(BJ) maps to the same form in CRYSTAL: the DFTD3 block after ENDDFT
    (CRYSTAL23 manual p. 152: VERSION 3 is the zero damping, VERSION 4 the Becke-Johnson one, ABC the three-body
    term, VERSION 2 the "Old D2 correction"), the deck is the one mace convert writes from the kept CIF and
    options file, and CRYSTAL's own reader gives the form back. D3(BJ) stays the -D3 keyword (section (1), byte for
    byte). D2 runs on PBE (not on HSE06: ``DISPERSION_FORM_REFUSED``, the case below)."""
    import dataclasses
    _needs_deck_stack()
    from mace.methods import dft
    s = qe_parent("F04_diamond_relax", tmp_path / "src")
    cases = (("zero", dataclasses.replace(dft.descriptor("HSE06"), dispersion="D3ZERO"), "HSE06",
              ["DFTD3", "VERSION", "3", "END"]),
             ("3b", dataclasses.replace(dft.descriptor("PBE0"), dispersion="D3BJ-3B"), "PBE0",
              ["DFTD3", "VERSION", "4", "ABC", "END"]),
             ("zero-3b", dataclasses.replace(dft.descriptor("HSE06"), dispersion="D3ZERO-3B"), "HSE06",
              ["DFTD3", "VERSION", "3", "ABC", "END"]),
             ("d2", dataclasses.replace(dft.descriptor("PBE"), dispersion="D2"), "PBE",
              ["DFTD3", "VERSION", "2", "END"]))
    for tag, method, keyword, block in cases:
        job = tmp_path / tag
        deck = write_crystal(s, job, crystal_calc(method))
        text = deck.read_text()
        assert _functional_line(text) == keyword, tag
        assert _after_enddft(text, len(block)) == block, tag
        assert text == reference_deck(job, tmp_path), tag
        got = codes.get("crystal").intent_from_input(deck).method
        assert (got.name, got.dispersion) == (method.name, method.dispersion), tag


def test_d2_on_hse06_is_dropped_with_crystal_s_limit():
    """CRYSTAL23 does not run D2 with HSE06 (its own error text, the dev-node probe in tests/data/cry_kw1/crystal23/
    README.md): the cross-code mapping drops the dispersion with the record's limit as a warning (ruling 5)."""
    import dataclasses
    from mace.codes import handoff as H
    from mace.codes.crystal.d12.d12_constants import DISPERSION_FORM_REFUSED
    from mace.core.handoff import map_intent
    from mace.core.intent import Intent
    from mace.methods import dft
    caps = codes.get("crystal").capabilities
    parent = Intent(method=dataclasses.replace(dft.descriptor("HSE06"), dispersion="D2"))
    m = map_intent(parent, parent_code="qe", child_code="crystal", data=H.ladder_data("qe", "crystal"),
                   child_candidates=H._candidates(caps, parent.method, code="crystal", kind="SP", structure=None,
                                                  ctx=None),
                   supported_dispersion=caps.dispersion, supported_corrections=caps.corrections, child_label="CRYSTAL",
                   dispersion_limits=caps.dispersion_limits)
    assert (m.intent.method.name, m.intent.method.dispersion) == ("HSE06", None)
    (drop,) = [x for x in m.substitutions if x.part == "dispersion"]
    assert drop.warning and DISPERSION_FORM_REFUSED[("D2", "HSE06")] in drop.reason


def test_a_chain_and_a_molecule_say_they_are_written_in_p1(tmp_path):
    """REV-P1-A 15: F24 polyacetylene (P2/m at 1e-3 Å, spglib, the review's probe) is written as mace convert writes
    it, and the note is the converter's line: by hand from ``F24_polyacetylene_v20.pwo:106-109`` its only exact
    operation is the inversion through the midpoint of the two C (and of the two H): rod group 2 (P -1), 2 unique
    atoms of 4, found and, by default for a chain (low_dim_symmetry NONE), not used. A molecule's deck is in the
    point group mace convert finds, and the notes are the converter's own lines: a boxed N2 (linear with a center, D∞h: written in its subgroup mmm,
    CRYSTAL's point group 16, one unique atom of two, its axis turned from x onto z); EC, which has no operation
    at 1e-5 Å and a twofold axis within 1e-3 Å, stays in point group 1 and the line names the nearest group."""
    _needs_deck_stack()
    from mace.codes.crystal import handoff_in
    from mace.core.structure import Structure
    chain = qe_parent("F24_polyacetylene_v20", tmp_path / "s", periodicity=1)
    p = handoff_in.prepare(crystal_calc(), chain, tmp_path / "chain")
    assert p.notes == ("Rod group 2 (P -1) found: 2 unique atoms of 4; written without symmetry; set "
                       "`low_dim_symmetry: AUTO` to use it",)
    n2 = structure_for_child(Structure.from_cell([7, 7], [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], None,
                                                 pbc=(False, False, False)), child_code="crystal", parent_code="qe")
    p = handoff_in.prepare(crystal_calc(), n2, tmp_path / "n2")
    assert p.notes == ("Point group 16 (D_2h, a subgroup of the linear molecule's D_∞h) found: 1 unique atom of 2. "
                       "The molecule was moved to CRYSTAL's axes: center at the origin, the molecule's axis on z.",
                       "Coordinates and tensor components in the output refer to these axes.")
    ec = handoff_in.prepare(crystal_calc(), qe_parent("F26_ec_mt_vac20", tmp_path / "s"), tmp_path / "ec")
    (line,) = ec.notes
    said = re.fullmatch(r"Point group: no symmetry within 1e-05 Å; nearest: C_2, off by (0\.\d{4}) Å: written "
                        r"without symmetry \(symmetrize the structure to use the group\)", line)
    assert said and 1e-5 < float(said.group(1)) < 1e-3, line


def test_frame_p1_and_atomspin_p1(tmp_path):
    """REV-P1-A 16: a rectangular Pmm2 slab with its 2-fold axis along y (spglib's standard setting puts that axis on
    c, so the slab's normal would move) is written in P1 with FRAME_P1, as mace convert writes it; hBN with +1/-1 on
    B/N is written in P1 with ATOMSPIN_P1, its two atoms numbered as listed (ATOMSPIN 2 / 1 1 2 -1)."""
    import dataclasses
    _needs_deck_stack()
    from mace.codes.crystal import handoff_in
    from mace.core.structure import Structure
    slab = structure_for_child(Structure.from_cell([6, 7, 7], [[0.0, 0.0, 0.0], [1.5, 1.2, 1.0], [1.5, 1.2, -1.0]],
                                                   [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], None],
                                                   pbc=(True, True, False)), child_code="crystal", parent_code="qe")
    p = handoff_in.prepare(crystal_calc(), slab, tmp_path / "frame")
    assert p.notes == (handoff_in.FRAME_P1.format(child="CRYSTAL", group="Pmm2 (25)"),)
    job = tmp_path / "frame-job"
    text = write_crystal(slab, job).read_text()
    assert text == reference_deck(job, tmp_path)
    lines = text.splitlines()
    assert lines[lines.index("SLAB") + 1].split() == ["1"]
    hbn = qe_parent("F08a_hbn_relax_2d", tmp_path / "h")
    spun = structure_for_child(dataclasses.replace(hbn, magmoms=(1.0, -1.0)), child_code="crystal", parent_code="qe",
                               magmom_source="site_moments")
    p = handoff_in.prepare(crystal_calc(), spun, tmp_path / "spin")
    assert handoff_in.ATOMSPIN_P1.format(child="CRYSTAL", d=2) in p.notes and p.atomspin == ((1, 1), (2, -1))
    lines = write_crystal(spun, tmp_path / "spin-job").read_text().splitlines()
    assert lines[lines.index("SLAB") + 1].split() == ["1"]
    i = lines.index("ATOMSPIN")
    assert [ln.split() for ln in lines[i + 1:i + 3]] == [["2"], ["1", "1", "2", "-1"]]


def test_a_doped_crystal_parent_hands_its_net_charge_on(tmp_path):
    """F1-16 (MIXED X-m9): CRYSTAL23 adds DOPING's electrons after the first diagonalization (manual p. 103), so the
    SCF header counts the electrons before them; the charge is read from the Mulliken count when the deck beside the
    output has DOPING. The committed real run (tests/data/handoff_structures/README.md): "N. OF ELECTRONS PER CELL
    20" (mgo_doping.out:303), "MULLIKEN POPULATION ANALYSIS - NO. OF ELECTRONS   21.000000" (:709); Mg + O = 12 + 8 =
    20 protons, so the net charge is 20 - 21 = -1 (hand). Without the deck the header's count is all MACE can read
    (0, as before)."""
    pytest.importorskip("ase", reason="the output's atoms are read through mace.gui.structures (ASE)")
    from mace.calculators import chargespin
    for name in ("mgo_doping.d12", "mgo_doping.out"):
        shutil.copyfile(HANDOFF / name, tmp_path / name)
    assert chargespin.from_file(tmp_path / "mgo_doping.out")["charge"] == -1
    (tmp_path / "mgo_doping.d12").unlink()
    assert chargespin.from_file(tmp_path / "mgo_doping.out")["charge"] == 0


def test_the_committed_doping_run_matches_its_readme():
    import hashlib
    text = (HANDOFF / "README.md").read_text(encoding="utf-8")
    for name in ("mgo_doping.d12", "mgo_doping.out"):
        digest = hashlib.sha256((HANDOFF / name).read_bytes()).hexdigest()
        assert ("`%s`" % name) in text and digest in text, name
