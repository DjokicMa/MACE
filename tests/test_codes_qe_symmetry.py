"""The every-symmetry matrix of the QE writer (PQ-B §2, QB-2; QE_PARITY §4.1 PQ-B item 2).

One case per 3D Bravais lattice (cubic P/I/F, tetragonal P/I, orthorhombic P/C/A/I/F, hexagonal P, trigonal R
written primitive and conventional, monoclinic P and C with unique axis b and c, triclinic), five 2D layers
(oblique, primitive and centered rectangular, square, hexagonal), the 1D chain, the 0D molecule (unit level) and an
AFM cell on a hexagonal lattice. Real CIFs where the repository has one (PQ-B §0 row 6), cells built from the
parameters below otherwise. Each case asserts (V2: spglib on the input structure, and the CRYSTAL k-mesh rule
``d12_constants.generate_k_points``/``slab_k_points`` on the conventional cell, imported as
``tests/test_slab_kmesh.py:28`` does; never ``scf_density_policy`` itself):
(a) spglib's space group (moment-aware types, 1e-5 Å) of the written cell equals the input's;
(b) the ``.pwi`` parses back (ASE ``espresso-in``) to the written cell within 1e-8 Å, with the input's volume per
atom; (c) ``K_POINTS`` equals the oracle's mesh: on the conventional vectors CRYSTAL's factors, on any other
basis (the primitive cell of a centered lattice) the mesh MACE's CRYSTAL decks get for a set mesh,
``d12_constants.symmetric_k_points`` (one factor for all three; O4, FIX-W15), and every operation of the written
cell maps the written mesh onto itself (checked point by point).
"""
import math
from pathlib import Path

import pytest

from mace import codes
from mace.codes.qe import write
from mace.core.structure import Structure, SymmetryHint

import qe_cells as cells
from test_codes_qe_write import ENTRY, make_calc, pwi_keys

spglib = pytest.importorskip("spglib")
pytest.importorskip("ase")                  # the writer's masses and the CIF reader (QE.md Q3 item 6)
from mace.codes.crystal.d12.d12_constants import LAYER_GROUP_ROWS, generate_k_points, slab_k_points, symmetric_k_points  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
#: the repository CIFs of PQ-B §0 row 6 (space group at 1e-5 Å as the brief measured it)
CIFS = {
    "cF": ("examples/suite/2-dense-3d/diamond/OPT/diamond_opt.cif", 227),
    "cI": ("examples/suite/1-porous/SOD/structure/SOD.cif", 217),
    # cP and tP: JARVIS structures that list every atom (P 1 files); hR: bismuth, R -3 m
    "cP": ("tests/fixtures/jarvis/JVASP-106626.cif", 221),
    "tP": ("tests/fixtures/jarvis/JVASP-100318.cif", 123),
    "hR": ("tests/data/hpcc_116/soc/cif/Bi.cif", 166),
    # the four SOC files name a group and list only x,y,z: read as the asymmetric unit of that group (the decks
    # beside them), not as the listed atoms alone (which have 221, 123 and 160: what these rows held before)
    "cI_W": ("tests/data/hpcc_116/soc/cif/W.cif", 229),
    "cP_CsPbI3": ("tests/data/hpcc_116/soc/cif/CsPbI3.cif", 221),
    "cF_HgTe": ("tests/data/hpcc_116/soc/cif/HgTe.cif", 216),
    "mC_b": ("tests/fixtures/jarvis/JVASP-76747.cif", 8),
    "hP": ("examples/gui/structures/hBN.cif", 194),
}


def _built(params, sites, numbers, magmoms=()):
    return cells.from_fractions(numbers, sites, cells.cell_from_parameters(*params), magmoms=magmoms)


#: built 3D cells: (a, b, c, α, β, γ) in Å and degrees, fractional sites, atomic numbers (test geometry, not physics)
BUILT = {
    "tI": ((3.0, 3.0, 5.0), ((0, 0, 0), (0.5, 0.5, 0.5)), (6, 6)),
    "oP": ((3.0, 4.0, 5.0), ((0, 0, 0),), (6,)),
    "oC": ((3.0, 4.0, 5.0), ((0, 0, 0), (0.5, 0.5, 0)), (6, 6)),
    "oA": ((3.0, 4.0, 5.0), ((0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.3), (0.5, 0.5, 0.8)), (6, 6, 7, 7)),
    "oI": ((3.0, 4.0, 5.0), ((0, 0, 0), (0.5, 0.5, 0.5)), (6, 6)),
    "oF": ((3.0, 4.0, 5.0), ((0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)), (6, 6, 6, 6)),
    "mP_b": ((3.0, 4.0, 5.0, 90, 100, 90), ((0, 0, 0), (0.5, 0.5, 0.5)), (6, 7)),
    "mP_c": ((3.0, 4.0, 5.0, 90, 90, 100), ((0, 0, 0), (0.5, 0.5, 0.5)), (6, 7)),
    # unique axis c: the centering is on a face that contains c (A here); a C-centered cell with unique c is P
    "mC_c": ((3.0, 4.0, 5.0, 90, 90, 100), ((0, 0, 0), (0, 0.5, 0.5)), (6, 6)),
    "aP": ((3.1, 3.4, 3.9, 77, 83, 71), ((0, 0, 0), (0.3, 0.4, 0.45)), (6, 7)),
}
#: 2D layers in xy (z = 0): (a, b, γ), sites, numbers, the layer group by its symbol in LAYER_GROUP_ROWS
LAYERS = {
    "oblique": ((3.0, 3.6, 75.0), ((0, 0), (0.3, 0.4)), (6, 7), "P1"),
    "rect_p": ((3.0, 4.0, 90.0), ((0, 0),), (6,), "Pmmm"),
    "rect_c": ((3.0, 5.0, 90.0), ((0, 0), (0.5, 0.5)), (6, 6), "Cmmm"),
    "square": ((3.0, 3.0, 90.0), ((0, 0),), (6,), "P4/mmm"),
    "hex": ((cells.HBN_A, cells.HBN_A, 120.0), ((1 / 3, 2 / 3), (2 / 3, 1 / 3)), (5, 7), "P-6m2"),
}
_LG = {row[1]: row[0] for row in LAYER_GROUP_ROWS}


@pytest.fixture(scope="module", autouse=True)
def qe_code():
    added = False
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(ENTRY)
        added = True
    yield
    if added:
        codes._unregister("qe")


@pytest.fixture
def pseudo(tmp_path, monkeypatch):
    folder = tmp_path / "pseudo"
    folder.mkdir()

    def stage(structure):
        for z in set(structure.numbers):
            el = write._symbol(z)
            # test data: z_valence = min(Z, 8)
            (folder / ("%s_std.upf" % el)).write_text(
                '<UPF version="2.0.1">\n<PP_HEADER\n   element="%s"\n   pseudo_type="NC"\n   functional="PBE"\n'
                '   z_valence="%8.2f"\n/>\n</UPF>\n' % (el, min(z, 8)), encoding="utf-8")
    # the user folder through the production route (PQ-D §1.6): [qe] pseudo_dir and default_pseudo_family = "user"
    site = tmp_path / "site.toml"
    site.write_text('[qe]\npseudo_dir = "%s"\ndefault_pseudo_family = "user"\n' % folder, encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    return stage


def _cif(path):
    """MACE's own CIF read (``mace.utils.cif_symbols.read_cif`` and the GUI's ``cif_deck_origin``, which applies
    the CIF's origin choice: ASE alone reads diamond_opt.cif's origin-choice-2 site as 16 atoms, not 8)."""
    pytest.importorskip("ase")
    from mace.gui.structures import cif_deck_origin
    from mace.utils.cif_symbols import read_cif
    atoms = cif_deck_origin(str(REPO / path), read_cif(str(REPO / path)))
    return Structure.from_cell(tuple(int(z) for z in atoms.numbers), tuple(map(tuple, atoms.positions.tolist())),
                               tuple(map(tuple, atoms.cell.tolist())), pbc=(True, True, True))


def _afm_hex():
    """NiAs-type AFM on a hexagonal lattice (a 3.6 Å, c 5.0 Å): Ni ±2 μB at z 0 and ½, As at the 2c sites."""
    return _built((3.6, 3.6, 5.0, 90, 90, 120), ((0, 0, 0), (0, 0, 0.5), (1 / 3, 2 / 3, 0.25), (2 / 3, 1 / 3, 0.75)),
                  (28, 28, 33, 33), magmoms=(2.0, -2.0, 0.0, 0.0))


def _layer(case):
    (a, b, gamma), sites, numbers, symbol = LAYERS[case]
    cell = cells.cell_from_parameters(a, b, 20.0, gamma=gamma)
    s = cells.from_fractions(numbers, [(x, y, 0.0) for x, y in sites], cell, pbc=(True, True, False))
    return Structure.from_cell(s.numbers, s.positions, s.lattice, pbc=(True, True, False),
                               symmetry=SymmetryHint(layer_group=_LG[symbol], source="test"))


def _types(numbers, magmoms):
    keys = sorted({(z, round(m, 2) + 0.0) for z, m in zip(numbers, magmoms or [0.0] * len(numbers))})
    return [keys.index((z, round(m, 2) + 0.0)) + 1 for z, m in zip(numbers, magmoms or [0.0] * len(numbers))]


def _dataset(lattice, fracs, types):
    ds = spglib.get_symmetry_dataset((lattice, fracs, types), symprec=1e-5)
    return ds


def _sg(lattice, fracs, types):
    return int(write._dataset_value(_dataset(lattice, fracs, types), "number"))


def _parsed(pwi_text, labels_to_types):
    k = pwi_keys(pwi_text)
    lattice = [[float(x) for x in r.split()] for r in k["CELL_PARAMETERS"]]
    fracs = [[float(x) for x in r.split()[1:4]] for r in k["ATOMIC_POSITIONS"]]
    labels = [r.split()[0] for r in k["ATOMIC_POSITIONS"]]
    return k, lattice, fracs, [labels_to_types[lab] for lab in labels], labels


def _volume(lattice):
    return abs(write._det(lattice))


def _assert_mesh_invariant(lat, fr, types, grid):
    """Every operation of the written cell maps the Γ-centered mesh (factor i on reciprocal vector i) onto itself:
    each point's image under (W^-1)^T (W in spglib's direct-basis rotations) is again a mesh point."""
    import numpy as np
    n = np.array(grid, float)
    pts = np.array(np.meshgrid(*[np.arange(g) for g in grid], indexing="ij")).reshape(3, -1).T / n
    for w in spglib.get_symmetry((lat, fr, types), symprec=1e-5)["rotations"]:
        img = pts @ np.linalg.inv(np.array(w, float))          # rows: k^T W^-1 = ((W^-1)^T k)^T
        steps = img * n
        assert np.allclose(steps, np.round(steps), atol=1e-6), (grid, w.tolist())


def _check_3d(structure, tmp_path, pseudo, values=None):
    pseudo(structure)
    values = {"qe.ecutwfc": 60.0, **(values or {})}
    pwi = write.write_input(codes.get("qe"), make_calc("SP", values), tmp_path, structure=structure, parent=None,
                            job_name="job")[0]
    mags = list(structure.magmoms) or [0.0] * len(structure.numbers)
    lat_in = [list(v) for v in structure.lattice]
    fr_in = write._fractional(structure.positions, lat_in)
    t_in = _types(structure.numbers, mags)
    sg_in = _sg(lat_in, fr_in, t_in)
    # one spglib type per written species: a label is one (element, moment) species (QE.md Q6), so the written
    # partition of the sites is moment-aware as the input's types are
    text = pwi.read_text()
    lab_type = {r.split()[0]: i for i, r in enumerate(pwi_keys(text)["ATOMIC_SPECIES"], 1)}
    k, lat, fr, t, _ = _parsed(text, lab_type)
    # (a) the written cell keeps the input's space group
    assert _sg(lat, fr, t) == sg_in
    # (b) ASE reads back the written cell; same volume per atom as the input
    atoms = pytest.importorskip("ase.io").read(str(pwi), format="espresso-in")
    assert max(abs(x - y) for r, s in zip(atoms.cell.tolist(), lat) for x, y in zip(r, s)) <= 1e-8
    cart = [[sum(f[i] * lat[i][j] for i in range(3)) for j in range(3)] for f in fr]
    assert max(abs(x - y) for r, s in zip(atoms.positions.tolist(), cart) for x, y in zip(r, s)) <= 1e-8
    assert math.isclose(_volume(lat) / len(fr), _volume(lat_in) / len(fr_in), rel_tol=1e-9)
    # (c) the k mesh: CRYSTAL's rule on the input's conventional cell, as factors on the written vectors
    conv = spglib.standardize_cell((lat_in, fr_in, t_in), to_primitive=False, symprec=1e-5)
    a, b, c = (math.sqrt(sum(x * x for x in v)) for v in conv[0])
    want = tuple(generate_k_points(a, b, c, "CRYSTAL", sg_in))
    if _volume(lat) < _volume(conv[0].tolist()) * (1 - 1e-6):          # not the conventional cell: centered
        want = tuple(symmetric_k_points(want, "CRYSTAL", sg_in))
    grid = tuple(int(x) for x in k["K_POINTS"][0].split()[:3])
    assert grid == want
    _assert_mesh_invariant(lat, fr, t, grid)
    print("matrix: sg %d, %d atoms written, K_POINTS %s" % (sg_in, len(fr), k["K_POINTS"][0]))
    return sg_in, k, len(fr)


@pytest.mark.parametrize("case", sorted(CIFS))
def test_repository_cifs(case, tmp_path, pseudo):
    path, sg = CIFS[case]
    structure = _cif(path)
    assert _check_3d(structure, tmp_path, pseudo)[0] == sg


def test_trigonal_r_conventional(tmp_path, pseudo):
    """hR written conventional: the hexagonal cell with 3× the atoms (QE.md D33)."""
    structure = _cif(CIFS["hR"][0])
    _, _, n_prim = _check_3d(structure, tmp_path / "p", pseudo)
    sg, _, n_conv = _check_3d(structure, tmp_path / "c", pseudo, {"qe.cell": "conventional"})
    assert sg == CIFS["hR"][1] == 166 and n_conv == 3 * n_prim


@pytest.mark.parametrize("case", sorted(BUILT))
def test_built_cells(case, tmp_path, pseudo):
    params, sites, numbers = BUILT[case]
    structure = _built(params + (90.0,) * (6 - len(params)), sites, numbers)
    _check_3d(structure, tmp_path, pseudo)


def test_afm_on_a_hexagonal_lattice(tmp_path, pseudo):
    sg, k, _ = _check_3d(_afm_hex(), tmp_path, pseudo)
    assert len(k["ATOMIC_SPECIES"]) == 3                    # Ni1 (+), Ni2 (-), As (QE.md Q6 split)


@pytest.mark.parametrize("case", sorted(LAYERS))
def test_2d_layers(case, tmp_path, pseudo):
    structure = _layer(case)
    pseudo(structure)
    pwi = write.write_input(codes.get("qe"), make_calc("SP", {"qe.ecutwfc": 60.0}), tmp_path, structure=structure,
                            parent=None, job_name="job")[0]
    text = pwi.read_text()
    k = pwi_keys(text)
    lat = [[float(x) for x in r.split()] for r in k["CELL_PARAMETERS"]]
    fr = [[float(x) for x in r.split()[1:4]] for r in k["ATOMIC_POSITIONS"]]
    # 20 Å vacuum on a flat layer: c = 20 Å (QE.md Q4), the layer at c/2, assume_isolated='2D'
    assert lat[2] == [0.0, 0.0, 20.0] and all(abs(f[2] - 0.5) < 1e-12 for f in fr) and k["assume_isolated"] == "'2D'"
    # (a) the written slab's space group equals the input layer's in an independent box (layer at z = 0)
    t = _types(structure.numbers, ())
    lat_in = [list(structure.lattice[0]), list(structure.lattice[1]), [0.0, 0.0, 20.0]]
    assert _sg(lat, fr, t) == _sg(lat_in, write._fractional(structure.positions, lat_in), t)
    # (b) ASE round trip
    atoms = pytest.importorskip("ase.io").read(str(pwi), format="espresso-in")
    assert max(abs(x - y) for r, s in zip(atoms.cell.tolist(), lat) for x, y in zip(r, s)) <= 1e-8
    # (c) generate_k_points then slab_k_points with the layer group (NewCifToD12.py's order)
    a, b = (math.sqrt(sum(x * x for x in v)) for v in lat[:2])
    want = slab_k_points(generate_k_points(a, b, 1.0, "SLAB", 1), structure.symmetry.layer_group, [a, b])
    assert tuple(int(x) for x in k["K_POINTS"][0].split()[:3]) == tuple(want)


def test_1d_chain(tmp_path, pseudo):
    structure = cells.polyacetylene()
    pseudo(structure)
    pwi = write.write_input(codes.get("qe"), make_calc("SP", {"qe.ecutwfc": 60.0}), tmp_path, structure=structure,
                            parent=None, job_name="job")[0]
    k = pwi_keys(pwi.read_text())
    a = cells.PA_A
    assert tuple(int(x) for x in k["K_POINTS"][0].split()[:3]) == tuple(generate_k_points(a, 1.0, 1.0, "POLYMER", 1))
    atoms = pytest.importorskip("ase.io").read(str(pwi), format="espresso-in")
    lat = [[float(x) for x in r.split()] for r in k["CELL_PARAMETERS"]]
    assert max(abs(x - y) for r, s in zip(atoms.cell.tolist(), lat) for x, y in zip(r, s)) <= 1e-8


def test_0d_unit_level(tmp_path, pseudo):
    """A molecule's box keeps every distance."""
    from test_codes_qe_write import _ec_molecule
    ec = _ec_molecule()
    pseudo(ec)
    backend = codes.get("qe")
    pwi = write.write_input(backend, make_calc("SP", {"qe.ecutwfc": 60.0}), tmp_path, structure=ec, parent=None,
                            job_name="job")[0]
    k = pwi_keys(pwi.read_text())
    lat = [[float(x) for x in r.split()] for r in k["CELL_PARAMETERS"]]
    fr = [[float(x) for x in r.split()[1:4]] for r in k["ATOMIC_POSITIONS"]]
    cart = [[sum(f[i] * lat[i][j] for i in range(3)) for j in range(3)] for f in fr]

    def dists(p):
        return sorted(math.dist(u, v) for i, u in enumerate(p) for v in p[i + 1:])
    assert max(abs(x - y) for x, y in zip(dists(cart), dists(ec.positions))) <= 1e-8
    assert k["K_POINTS"] == ["1 1 1 0 0 0"]


# --- O4 (FIX-W15): the written primitive cells of the corpus's centered outputs against CRYSTAL --------------------
def test_o4_centered_corpus_meshes_match_crystal(tmp_path, pseudo):
    """Every centered non-cubic corpus output of PQ-B1's O4 table (``test_core_kmesh_scf_density.py``), written
    primitive: the mesh is one the written cell's symmetry maps onto itself, equals CRYSTAL's rule
    (``symmetric_k_points(generate_k_points(...))``) and, where the deck that ran used that rule, CRYSTAL's own
    SHRINK factors, with the record's irreducible count = CRYSTAL's printed ``NUMBER OF K POINTS IN THE IBZ``
    (V2: path and printed line per row in the failure text; table ``pq-b1/o4_table.txt``)."""
    from conftest import TEST_DATA
    from test_core_kmesh_scf_density import CENTERED_BY_LATTICE, _printed
    if not TEST_DATA.is_dir() or not any(TEST_DATA.rglob("*.out")):
        pytest.skip("the read-only test/ corpus is not linked")
    import json
    from mace.codes.crystal.backend import CrystalBackend
    from mace.gui.structures import read_d12
    backend = CrystalBackend()
    rows, same_as_deck = 0, 0
    for out in sorted(TEST_DATA.rglob("*.out")):
        symbol, shrink, ibz = _printed(out)
        if symbol is None or ibz is None or symbol[0] not in "ABCFIR" or len(symbol) >= 3 and symbol[2] in ("3", "-3"):
            continue
        deck = out.with_suffix(".d12")
        s = backend.input_structure(deck) if deck.is_file() else backend.final_structure(out)
        gate = int(read_d12(deck)["source"]["deck_spacegroup"]) if deck.is_file() else None
        lat_in = [list(v) for v in s.lattice]
        fr_in = write._fractional(s.positions, lat_in)
        types = _types(s.numbers, [0.0] * len(s.numbers))
        symprec = next(p for p in (1e-5, 1e-4, 1e-3) if gate is None or _sg_at(lat_in, fr_in, types, p) == gate)
        pseudo(s)
        paths = write.write_input(codes.get("qe"), make_calc("SP", {"qe.ecutwfc": 60.0, "qe.symprec": symprec}),
                                  tmp_path / str(rows), structure=s, parent=None, job_name="job")
        text = paths[0].read_text()
        lab_type = {r.split()[0]: i for i, r in enumerate(pwi_keys(text)["ATOMIC_SPECIES"], 1)}
        k, lat, fr, t, _ = _parsed(text, lab_type)
        grid = tuple(int(x) for x in k["K_POINTS"][0].split()[:3])
        sg = _sg_at(lat_in, fr_in, types, symprec)
        conv = spglib.standardize_cell((lat_in, fr_in, types), to_primitive=False, symprec=symprec)
        a, b, c = (math.sqrt(sum(x * x for x in v)) for v in conv[0])
        rule = tuple(symmetric_k_points(tuple(generate_k_points(a, b, c, "CRYSTAL", sg)), "CRYSTAL", sg))
        where = "%s:%d %r" % (out.relative_to(TEST_DATA), ibz[0], ibz[1])
        assert grid == rule and len(set(grid)) == 1, (where, grid, rule)
        _assert_mesh_invariant(lat, fr, t, grid)
        if grid == tuple(shrink):
            same_as_deck += 1
            n_irr = json.loads(paths[1].read_text())["run"]["kmesh"]["n_irr"]
            assert n_irr == ibz[2], (where, grid, n_irr)
        rows += 1
    assert rows == sum(CENTERED_BY_LATTICE.values())
    # the other 5 decks ran a mesh their own settings chose, not CRYSTAL's rule: OPT/Ag1Cl2_*, OPT/Ag1Cl5_*,
    # OPT/Ag2Cl1_* (5 5 5; rule 12 12 12) and OPT/2_dia2_opt_BULK_OPTGEOM, OPT/2_dia2_opt_rev1 (15 15 15; rule 12)
    assert same_as_deck == rows - 5


def _sg_at(lattice, fracs, types, symprec):
    return int(write._dataset_value(spglib.get_symmetry_dataset((lattice, fracs, types), symprec=symprec), "number"))
