"""The comparison behind ``mace.core.names.material_for`` and ``same_material`` (``names_join.same_structure``),
measured (PLAN-NAMES §3.5; NAMES-c1a row 1).

Rocksalt NiO in seven cell choices is one structure (primitive, conventional, 2x2x2 supercell, the other origin,
the doubled antiferromagnetic cell with and without moments, the conventional cell turned with its atoms reordered);
+0.5 % and +1 % are another. hBN as CRYSTAL prints it (no third vector) and as pw.x inputs with 20 Å and 35 Å of
vacuum, with and without ``assume_isolated``, is one structure; graphene and hBN, a conformer of EC, a vacancy and a
substitution in a NiO supercell are others. A chain turned about its axis is the same chain. The suite's diamond SP
deck (the conventional cell) is its output (the primitive cell). A comparison of up to ``GIVEN_MAX`` given atoms is
decided; one of more is not compared (by size). Real outputs of the example suite (``examples/suite``, unpacked into
the test's folder).

The example suite's database, leave one out (C2N-11): every calculation of a material of more than one,
asked against its material without that calculation, joins it (no test 5).
"""
import lzma
import math
import shutil
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("spglib")

from mace import codes
from mace.core.structure import Structure
from mace.database import names_join as J

REPO = Path(__file__).resolve().parent.parent
SUITE = REPO / "examples" / "suite"


def unpacked(rel, tmp):
    """A suite file in ``tmp`` (its ``.xz`` unpacked)."""
    src, dst = SUITE / rel, Path(tmp) / Path(rel).name
    if src.is_file():
        shutil.copyfile(src, dst)
    else:
        dst.write_bytes(lzma.decompress((SUITE / (rel + ".xz")).read_bytes()))
    return dst


def S(numbers, positions, vectors, **kw):
    lat = list(vectors) + [None] * (3 - len(vectors))
    return Structure.from_cell(numbers, positions, lat, pbc=tuple(v is not None for v in lat), **kw)


def vectors(s):
    return [v for v in s.lattice if v is not None]


def supercell(s, P):
    L = np.array(vectors(s))
    newL = np.array(P, int) @ L
    inv = np.linalg.inv(newL)
    nums, pos = [], []
    for i in range(-3, 4):
        for j in range(-3, 4):
            for k in range(-3, 4):
                shifted = np.array(s.positions) + np.array([i, j, k]) @ L
                for z, f, p in zip(s.numbers, shifted @ inv, shifted):
                    if np.all(f >= -1e-9) and np.all(f < 1 - 1e-9):
                        nums.append(z)
                        pos.append(tuple(p))
    return S(nums, pos, [tuple(v) for v in newL])


def scaled(s, f):
    return S(s.numbers, [tuple(f * np.array(p)) for p in s.positions], [tuple(f * np.array(v)) for v in vectors(s)])


def turned(s, seed=1):
    """``s`` turned by a random rotation, moved, its atoms in another order."""
    r = np.random.default_rng(seed)
    q, _ = np.linalg.qr(r.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    order = r.permutation(len(s.numbers))
    t = r.normal(size=3)
    return S([s.numbers[i] for i in order], [tuple(q @ np.array(s.positions[i]) + t) for i in order],
             [tuple(q @ np.array(v)) for v in vectors(s)])


def moved(s, d=0.05):
    return S(s.numbers, [tuple(np.array(p) + (d if i == 0 else 0, 0, 0)) for i, p in enumerate(s.positions)],
             vectors(s))


A = 4.17
CONV = S([28] * 4 + [8] * 4,
         [tuple(A * np.array(p)) for p in [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                                           (.5, 0, 0), (0, .5, 0), (0, 0, .5), (.5, .5, .5)]],
         [(A, 0, 0), (0, A, 0), (0, 0, A)])
PRIM = S([28, 8], [(0, 0, 0), (A / 2, A / 2, A / 2)], [tuple(A / 2 * np.array(v)) for v in [(0, 1, 1), (1, 0, 1),
                                                                                             (1, 1, 0)]])
SUP = supercell(PRIM, [[2, 0, 0], [0, 2, 0], [0, 0, 2]])
AFM = supercell(PRIM, [[1, 1, 0], [0, 1, 1], [1, 0, 1]])

SEVEN = {
    "primitive": PRIM,
    "conventional": CONV,
    "2x2x2 supercell": SUP,
    "the other origin": S([8] * 4 + [28] * 4, [tuple(np.array(p) + (A / 2, 0, 0))
                                               for p in CONV.positions[4:] + CONV.positions[:4]], vectors(CONV)),
    "the doubled AFM cell": AFM,
    # moments are not read, on purpose: two orderings of one cell are one material
    "the doubled AFM cell with its moments": S(AFM.numbers, AFM.positions, vectors(AFM), magmoms=tuple(
        (1.7 if i % 2 == 0 else -1.7) if z == 28 else 0.0 for i, z in enumerate(AFM.numbers))),
    "the conventional cell turned, atoms reordered": turned(CONV),
}


@pytest.mark.parametrize("label", sorted(SEVEN))
def test_the_seven_cells_of_rocksalt_nio_are_one_structure(label):
    assert J.same_structure(PRIM, SEVEN[label]) is True


@pytest.mark.parametrize("f", [1.005, 1.01])
def test_a_strained_cell_is_another_structure(f):
    assert J.same_structure(PRIM, scaled(PRIM, f)) is False
    assert J.same_structure(CONV, scaled(CONV, f)) is False


def test_a_defect_cell_is_not_its_host():
    vacancy = S(SUP.numbers[:-1], SUP.positions[:-1], vectors(SUP))
    substituted = S([12] + list(SUP.numbers[1:]), SUP.positions, vectors(SUP))
    assert J.same_structure(SUP, vacancy) is False
    assert J.same_structure(SUP, substituted) is False


def test_crystal_s_228_for_ni_is_28():
    g28 = {"cell": {}, "numbers": [28, 8], "positions": list(PRIM.positions), "vectors": vectors(PRIM)}
    assert J.same_structure(g28, dict(g28, numbers=[228, 8])) is True


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("names_measure")
    crystal = codes.get("crystal")
    got = {k: crystal.final_structure(unpacked(rel, tmp)) for k, rel in (
        ("hbn", "3-slab-2d/hBN/SP/hBN_sp.out"), ("graphene", "3-slab-2d/graphene/SP/graphene_sp.out"),
        ("ec", "5-molecule-0d/EC/SP/EC_sp.out"), ("diamond", "2-dense-3d/diamond/SP/diamond_sp.out"),
        ("chain", "4-polymer-1d/polyacetylene/SP/polyacetylene_sp.out"))}
    got["pwi"] = unpacked("qe/3-slab-2d/hBN/SP/hBN_dft_qe_sp_HSE06-D3_pdnc04.pwi", tmp).read_text()
    got["tmp"] = tmp
    return got


def pwi(runs, vacuum, isolated=True):
    """hBN as a pw.x input of CRYSTAL's printed geometry, ``vacuum`` Å between the layers."""
    s, src = runs["hbn"], runs["pwi"]
    va, vb = vectors(s)
    z = [p[2] for p in s.positions]
    lines = ["CELL_PARAMETERS angstrom", "  %.10f %.10f %.10f" % va, "  %.10f %.10f %.10f" % vb,
             "  0 0 %.10f" % (max(z) - min(z) + vacuum), "ATOMIC_POSITIONS angstrom"]
    for zz, p in zip(s.numbers, s.positions):
        lines.append("  %s %.10f %.10f %.10f" % ({5: "B", 7: "N"}[zz], p[0], p[1], p[2] - min(z) + vacuum / 2))
    text = src.split("CELL_PARAMETERS")[0] + "\n".join(lines) + "\nK_POINTS" + src.split("K_POINTS")[1]
    if not isolated:
        text = text.replace("  assume_isolated = '2D'\n", "")
    f = runs["tmp"] / ("hbn_%g_%s.pwi" % (vacuum, isolated))
    f.write_text(text)
    return codes.get("qe").input_structure(f)


def test_a_slab_is_compared_on_its_periodic_axes_only(runs):
    cry = runs["hbn"]
    v20, v35 = pwi(runs, 20.0), pwi(runs, 35.0)
    assert v20.periodicity == 2 and cry.periodicity == 2
    assert J.same_structure(cry, v20) is True
    assert J.same_structure(v20, v35) is True
    # turned in its plane
    assert J.same_structure(cry, S(v20.numbers, [(p[1], -p[0], p[2]) for p in v20.positions],
                                   [(v[1], -v[0], v[2]) for v in vectors(v20)])) is True
    # a pw.x 3D cell (no assume_isolated): the slab is read from its vacuum
    v20_3d, v35_3d = pwi(runs, 20.0, False), pwi(runs, 35.0, False)
    assert v20_3d.periodicity == 3
    assert J.same_structure(cry, v20_3d) is True
    assert J.same_structure(v20_3d, v35_3d) is True
    assert J.same_structure(runs["graphene"], cry) is False
    # two slabs of one formula and one layer group: CRYSTAL's relaxed hBN (a = 2.4949 Å) and pw.x's (2.504 Å)
    qe = codes.get("qe").input_structure(runs["tmp"] / "hBN_dft_qe_sp_HSE06-D3_pdnc04.pwi")
    assert J.same_structure(cry, qe) is False


def test_a_chain_turned_about_its_axis_is_the_same_chain(runs):
    po = runs["chain"]
    t = math.radians(37)
    rot = [(p[0], p[1] * math.cos(t) - p[2] * math.sin(t), p[1] * math.sin(t) + p[2] * math.cos(t))
           for p in po.positions]
    assert J.same_structure(po, S(po.numbers, rot, vectors(po))) is True


def test_a_molecule_by_its_distances(runs):
    ec = runs["ec"]
    P = np.array(ec.positions)
    Z = list(ec.numbers)
    cs = [i for i, z in enumerate(Z) if z == 6]
    hs = [i for i, z in enumerate(Z) if z == 1]
    near = {h: min(cs, key=lambda c: np.linalg.norm(P[h] - P[c])) for h in hs}
    c1, c2 = [c for c in cs if sum(1 for h in hs if near[h] == c) == 2][:2]
    axis = (P[c2] - P[c1]) / np.linalg.norm(P[c2] - P[c1])
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + math.sin(math.radians(60)) * K + (1 - math.cos(math.radians(60))) * K @ K
    Q = P.copy()
    for h in hs:
        if near[h] == c1:
            Q[h] = P[c1] + R @ (P[h] - P[c1])
    assert J.same_structure(ec, S(Z, [tuple(x) for x in Q], [])) is False       # a conformer
    assert J.same_structure(ec, turned(ec)) is True
    # a mirror image has the same sorted distances and is the same structure here, on purpose (C2N-19)
    assert J.same_structure(ec, S(Z, [(-x, y, z) for x, y, z in P], [])) is True


def test_an_fcc_deck_is_its_primitive_output(runs):
    pytest.importorskip("ase")
    deck = codes.get("crystal").input_structure(unpacked("2-dense-3d/diamond/SP/diamond_sp.d12", runs["tmp"]))
    assert len(deck.numbers) == 8 and len(runs["diamond"].numbers) == 2
    assert J.same_structure(deck, runs["diamond"]) is True


def p1(n, seed):
    r = np.random.default_rng(seed)
    L = np.diag([(n * 11.0) ** (1 / 3)] * 3) @ (np.eye(3) + 0.1 * r.normal(size=(3, 3)))
    pos = []
    while len(pos) < n:
        f = r.random(3) @ L
        if all(np.linalg.norm(f - q) > 1.6 for q in pos):
            pos.append(f)
    return S([28 if i % 2 == 0 else 8 for i in range(n)], [tuple(p) for p in pos], [tuple(v) for v in L])


@pytest.mark.parametrize("n", [2, 50, 200, 500])
def test_each_comparison_is_decided_up_to_the_size_rule_and_not_compared_past_it(n):
    s = p1(n, n)
    for other, want in ((turned(s), True), (p1(n, n + 1), False), (moved(s), False)):
        if n > J.GIVEN_MAX:
            with pytest.raises(J.NotCompared, match="size"):
                J.same_structure(s, other)
        else:
            assert J.same_structure(s, other) is want
    big = supercell(CONV, [[4, 0, 0], [0, 4, 0], [0, 0, 4]]) if n == 500 else None
    if big is not None:
        with pytest.raises(J.NotCompared, match="size"):      # 512 atoms given
            J.same_structure(big, turned(big))


@pytest.fixture(scope="module")
def suite_db(tmp_path_factory):
    from mace.database.materials import MaterialDatabase
    from test_value_parity_routes import cli
    root = tmp_path_factory.mktemp("names_suite")
    suite = root / "suite"
    cli(root, "examples", "copy", suite)
    cli(root, "examples", "hydrate", suite)
    return MaterialDatabase(str(suite / "materials.db"))


def test_every_run_of_the_suite_joins_its_material_without_itself(suite_db):
    from mace.database.materials import create_material_id_from_file
    from mace.database.populate_completed_jobs import _recorded_path
    db = suite_db
    with db._get_connection() as conn:
        mats = [r[0] for r in conn.execute("SELECT material_id FROM materials ORDER BY material_id")]
    asked, wrong = 0, []
    for mid in mats:
        m = J._Material(db, mid)
        if len(m.calcs) < 2:
            continue
        for c in m.calcs:
            inp, out = _recorded_path(db, c.get("input_file")), _recorded_path(db, c.get("output_file"))
            name = create_material_id_from_file(Path(inp or out).name)
            got = J._join(db, name, inp or out, output_path=out, code=c.get("code"), skip={c["calc_id"]})
            asked += 1
            if got.test == 5:
                wrong.append((mid, inp or out, got))
    assert asked > 100
    assert wrong == []
