"""mace/core/kmesh.py (CORE §4): KMesh (K1), the reciprocal lengths, grid_from_spacing (K2 parity with the
1.1.6 transport mesh, K3), map_kmesh (K4) and the policy table (K6).

K2 is parity, not sharing: the CRYSTAL transport rule (Crystal_d3/d3_config.transport_mesh) is called here
as the oracle, never by mace/core. The gate is the chain over every suite output and, when the corpus is
bound into test/, every corpus output: core reciprocal_lengths from d3_bz.structure_of(out)["cell"] ->
grid_from_spacing equals transport_mesh's IS for every configuration.
"""
import ast
import lzma
import math
import sys
import time

import pytest

from conftest import REPO_ROOT
from helpers import CORPUS

from mace.core import kmesh as K
from mace.core.kmesh import (KMesh, KPolicy, POLICIES, grid_from_spacing, map_kmesh, policy_impl,
                             reciprocal_lengths, register_policy_impl, spacing_of)

KMESH_PY = REPO_ROOT / "mace" / "core" / "kmesh.py"
SUITE = REPO_ROOT / "examples" / "suite"
TWO_PI = 2.0 * math.pi
CONFIGS = ([{"k_resolution": "standard"}, {"k_resolution": "fine"}]
           + [{"k_resolution": "spacing", "k_spacing": s} for s in (0.02, 0.05, 0.1, 0.3)])
# floors pinned after the first run (P2-A2, 2026-10-29): suite 63 outputs, 7 without a cell, 56 compared;
# corpus 707 outputs, 398 without a cell, 309 compared
SUITE_COMPARED_FLOOR = 56
CORPUS_READ_FLOOR = 700
CORPUS_COMPARED_FLOOR = 309


@pytest.fixture(scope="module")
def crystal():
    """d3_config and d3_bz, imported as tests/test_transport_kmesh.py imports them."""
    pytest.importorskip("numpy")
    from mace.codes.crystal.d3 import d3_bz
    from mace.codes.crystal.d3 import d3_config
    return d3_config, d3_bz


@pytest.fixture
def policy_registry():
    # the registry is module-global: put back what other modules registered (QE's scf_density)
    saved = dict(K._POLICY_IMPLS)
    K._reset_policy_impls()
    yield
    K._reset_policy_impls()
    K._POLICY_IMPLS.update(saved)


def _close(a, b, rel=1e-12):
    return all(math.isclose(x, y, rel_tol=rel, abs_tol=1e-15) for x, y in zip(a, b))


# ---------------------------------------------------------------------------- K1
@pytest.mark.parametrize("kwargs", [
    dict(grid=(0, 1, 1)),
    dict(grid=(2, -1, 1)),
    dict(grid=(2.0, 2, 2)),
    dict(grid=(True, 1, 1)),
    dict(grid=[2, 2, 2]),
    dict(grid=(2, 2)),
    dict(grid=(2, 2, 2), shift=(2, 0, 0)),
    dict(grid=(2, 2, 2), shift=(0, -1, 0)),
    dict(grid=(2, 2, 2), shift=(0, 0)),
    dict(grid=(2, 2, 2), pbc=(True, True, False)),
    dict(grid=(2, 2, 1), shift=(0, 0, 1), pbc=(True, True, False)),
    dict(grid=(2, 2, 2), pbc=(1, 1, 1)),
    dict(grid=(2, 2, 2), pbc=[True, True, True]),
    dict(grid=(2, 2, 2), spacing=0.0),
    dict(grid=(2, 2, 2), spacing=-0.1),
    dict(grid=(2, 2, 2), spacing=1),
    dict(grid=(2, 2, 2), spacing=float("nan")),
    dict(grid=(2, 2, 2), spacing=float("inf")),
    dict(grid=(2, 2, 2), gilat=0),
    dict(grid=(2, 2, 2), gilat=2.0),
    dict(grid=(2, 2, 2), rule=None),
    dict(grid=(2, 2, 2), cell=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
    dict(grid=(2, 2, 2), cell=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1))),
    dict(grid=(2, 2, 2), cell=([1.0, 0.0, 0.0], (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
    dict(grid=(2, 2, 2), cell=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, float("nan")))),
])
def test_k1_errors(kwargs):
    with pytest.raises(ValueError, match="^K1: "):
        KMesh(**kwargs)


def test_k1_rejects_numpy_scalars_in_the_bare_constructor():
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match="^K1: "):
        KMesh(grid=(np.int64(2), 2, 2))
    with pytest.raises(ValueError, match="^K1: "):
        KMesh(grid=(2, 2, 2), spacing=np.float64(0.1))
    # the named constructor coerces them (C3b)
    m = KMesh.from_dict({"grid": np.array([2, 2, 1]), "pbc": np.array([True, True, False]),
                         "spacing": np.float64(0.1), "cell": np.eye(3) * 2.5})
    assert m == KMesh(grid=(2, 2, 1), pbc=(True, True, False), spacing=0.1,
                      cell=((2.5, 0.0, 0.0), (0.0, 2.5, 0.0), (0.0, 0.0, 2.5)))
    assert all(type(n) is int for n in m.grid) and type(m.spacing) is float


def test_valid_meshes_and_hashing():
    a = KMesh(grid=(8, 8, 1), shift=(1, 1, 0), pbc=(True, True, False), spacing=0.05,
              cell=((2.46, 0.0, 0.0), (-1.23, 2.130422, 0.0), None), gilat=16, rule="spacing:0.05")
    b = KMesh(grid=(8, 8, 1), shift=(1, 1, 0), pbc=(True, True, False), spacing=0.05,
              cell=((2.46, 0.0, 0.0), (-1.23, 2.130422, 0.0), None), gilat=16, rule="spacing:0.05")
    assert a == b and hash(a) == hash(b) and len({a, b}) == 1
    assert KMesh(grid=(1, 1, 1), pbc=(False, False, False)).grid == (1, 1, 1)
    with pytest.raises(Exception):
        a.grid = (1, 1, 1)


def test_dict_round_trip():
    for m in (KMesh(grid=(4, 4, 4)),
              KMesh(grid=(8, 8, 1), shift=(1, 0, 0), pbc=(True, True, False), spacing=0.0154,
                    cell=((2.46, 0.0, 0.0), (-1.23, 2.130422, 0.0), None), gilat=16, rule="crystal:is"),
              KMesh(grid=(30, 1, 1), pbc=(True, False, False), cell=((2.46, 0.1, 0.0), None, None))):
        d = m.to_dict()
        assert type(d["grid"]) is list and (d["cell"] is None or type(d["cell"]) is list)
        assert KMesh.from_dict(d) == m


def test_json_round_trip_through_canonical_json():
    """C5: to_dict -> identity.canonical_json -> json.loads -> from_dict gives the same mesh, and the text is
    canonical (sorted keys, no spaces) and stable."""
    import json
    from mace.core.identity import canonical_json
    for m in (KMesh(grid=(4, 4, 4)),
              KMesh(grid=(8, 8, 1), shift=(1, 0, 0), pbc=(True, True, False), spacing=0.1 + 0.2,
                    cell=((2.46, 0.0, 0.0), (-1.23, 2.130422, 0.0), None), gilat=16, rule="spacing:0.30000000000000004"),
              KMesh(grid=(1, 1, 1), pbc=(False, False, False), cell=(None, None, None))):
        text = canonical_json(m.to_dict())
        back = KMesh.from_dict(json.loads(text))
        assert back == m and hash(back) == hash(m)
        assert canonical_json(back.to_dict()) == text
        assert ", " not in text and ": " not in text
        assert list(json.loads(text)) == sorted(json.loads(text))
    assert canonical_json(KMesh(grid=(2, 3, 1), pbc=(True, True, False)).to_dict()) == (
        '{"cell":null,"gilat":null,"grid":[2,3,1],"pbc":[true,true,false],"rule":"","shift":[0,0,0],'
        '"spacing":null}')


# ---------------------------------------------------------------------------- reciprocal lengths
def test_reciprocal_lengths_3d():
    a = 3.5448
    assert _close(reciprocal_lengths(((a, 0, 0), (0, a, 0), (0, 0, a)), (True, True, True)), [TWO_PI / a] * 3)
    fcc = ((0.0, a / 2, a / 2), (a / 2, 0.0, a / 2), (a / 2, a / 2, 0.0))
    b = TWO_PI * math.sqrt(3) / a          # |b| of the fcc primitive cell
    assert _close(reciprocal_lengths(fcc, (True, True, True)), [b] * 3)


def test_reciprocal_lengths_2d_is_the_in_plane_rule():
    a1, a2 = (2.46, 0.0, 0.0), (-1.23, 2.1304224, 0.0)
    area = abs(a1[0] * a2[1] - a1[1] * a2[0])
    expect = (TWO_PI * math.hypot(*a2[:2]) / area, TWO_PI * math.hypot(*a1[:2]) / area, 0.0)
    pbc = (True, True, False)
    for third in (None, (0.0, 0.0, 500.0), (3.0, -7.0, 500.0), (0.0, 0.0, 0.0)):
        got = reciprocal_lengths((a1, a2, third), pbc)
        assert _close(got, expect) and got[2] == 0.0, third
    # an oblique, tilted plane: the rule holds in any orientation
    t1, t2 = (1.0, 2.0, 2.0), (3.0, -1.0, 0.5)
    cr = (t1[1] * t2[2] - t1[2] * t2[1], t1[2] * t2[0] - t1[0] * t2[2], t1[0] * t2[1] - t1[1] * t2[0])
    area = math.sqrt(sum(c * c for c in cr))
    got = reciprocal_lengths((t1, t2, None), pbc)
    assert _close(got, (TWO_PI * math.sqrt(sum(c * c for c in t2)) / area,
                        TWO_PI * math.sqrt(sum(c * c for c in t1)) / area, 0.0))


def test_reciprocal_lengths_1d_and_0d():
    for a in ((2.555, 0.0, 0.0), (1.0, -2.0, 0.3), (0.0, 0.0, 4.2)):
        got = reciprocal_lengths((a, None, None), (True, False, False))
        assert _close(got, (TWO_PI / math.sqrt(sum(x * x for x in a)), 0.0, 0.0)), a
    # the periodic axis need not be the first one
    assert _close(reciprocal_lengths((None, (0.0, 3.0, 0.0), None), (False, True, False)), (0.0, TWO_PI / 3, 0.0))
    assert reciprocal_lengths(None, (False, False, False)) == (0.0, 0.0, 0.0)


def test_reciprocal_lengths_numpy_and_formal_rows():
    """C5: rows on non-periodic axes never enter the result, so a numpy cell whose out-of-plane row is a
    non-orthogonal 500 Å vector gives the values of the same cell with None rows."""
    np = pytest.importorskip("numpy")
    a1, a2 = [2.504, 0.0, 0.0], [-1.252, 2.168528, 0.0]
    ref = reciprocal_lengths((a1, a2, None), (True, True, False))
    slanted = np.array([a1, a2, [40.0, -25.0, 500.0]])
    assert reciprocal_lengths(slanted, np.array([True, True, False])) == ref
    assert all(type(x) is float for x in ref)
    chain = np.array([[2.46, 0.0, 0.0], [10.0, 500.0, 0.0], [3.0, 2.0, 500.0]])
    assert reciprocal_lengths(chain, (True, False, False)) == reciprocal_lengths(([2.46, 0.0, 0.0], None, None),
                                                                                (True, False, False))


def test_reciprocal_lengths_errors():
    with pytest.raises(ValueError):
        reciprocal_lengths(((1.0, 0, 0), None, (0, 0, 1.0)), (True, True, True))
    with pytest.raises(ValueError):
        reciprocal_lengths(((1.0, 0, 0), (2.0, 0, 0), None), (True, True, False))
    with pytest.raises(ValueError):
        reciprocal_lengths(((0.0, 0, 0), None, None), (True, False, False))
    with pytest.raises(ValueError):
        reciprocal_lengths(((1.0, 0, 0), (0, 1.0, 0)), (True, True, False))


# ---------------------------------------------------------------------------- K3 and the rule
@pytest.mark.parametrize("args", [
    ((1.0, 1.0), 0.1, (True, True, True)),
    ((1.0, 1.0, 1.0, 1.0), 0.1, (True, True, True)),
    ((1.0, float("nan"), 1.0), 0.1, (True, True, True)),
    ((1.0, 1.0, float("inf")), 0.1, (True, True, False)),
    ((1.0, 1.0, 1.0), 0.0, (True, True, True)),
    ((1.0, 1.0, 1.0), -0.1, (True, True, True)),
    ((1.0, 1.0, 1.0), float("nan"), (True, True, True)),
    ((1.0, 0.0, 1.0), 0.1, (True, True, True)),
    ((1.0, -1.0, 1.0), 0.1, (True, True, True)),
])
def test_k3_errors(args):
    with pytest.raises(ValueError, match="^K3: "):
        grid_from_spacing(*args)


def test_grid_from_spacing_rule():
    assert grid_from_spacing((1.0, 1.0, 0.0), 0.1, (True, True, False)) == (10, 10, 1)   # 1e-9 slack: not 11
    assert grid_from_spacing((1.0 + 1e-12, 1.0, 0.0), 0.1, (True, True, False))[0] == 10
    assert grid_from_spacing((1.01, 0.0, 0.0), 0.1, (True, False, False)) == (11, 1, 1)
    assert grid_from_spacing((0.01, 0.01, 0.01), 5.0, (True, True, True)) == (1, 1, 1)   # never below 1
    assert grid_from_spacing((0.0, 0.0, 0.0), 0.1, (False, False, False)) == (1, 1, 1)
    assert all(type(n) is int for n in grid_from_spacing((3.07, 3.07, 3.07), 0.064, (True,) * 3))


# ---------------------------------------------------------------------------- K2 parity
def _check_parity(C, recip, core_r3=None):
    """For every configuration: the core grid from recip (transcription) and from core_r3 (the chain)
    equals transport_mesh's IS with parent IS 1."""
    dim = len(recip)
    pbc = tuple(i < dim for i in range(3))
    r3 = [recip[i] if i < dim else 0.0 for i in range(3)]
    bad = []
    for cfg in CONFIGS:
        n = C.transport_mesh(cfg, 1, list(recip))[0]
        sp = C.transport_k_spacing(cfg, dim)
        got = max(grid_from_spacing(r3, sp, pbc)[i] for i in range(dim))
        chain = got if core_r3 is None else max(grid_from_spacing(core_r3, sp, pbc)[i] for i in range(dim))
        if got != n or chain != n:
            bad.append((cfg, n, got, chain))
    return bad


def test_k2_existing_literals(crystal):
    C, _ = crystal
    # tests/test_transport_kmesh.py:72-79
    for recip in ([3.070] * 3, [2.908, 2.908], [2.555], [2.9, 2.9]):
        assert not _check_parity(C, recip), recip
    pbc2 = (True, True, False)
    assert grid_from_spacing([2.9, 2.9, 0.0], 0.1, pbc2) == (29, 29, 1)
    assert grid_from_spacing([2.555, 0.0, 0.0], 0.1, (True, False, False)) == (26, 1, 1)
    assert grid_from_spacing([3.070] * 3, C.TRANSPORT_K_STANDARD[3], (True,) * 3)[0] == math.ceil(
        3.070 / C.TRANSPORT_K_STANDARD[3])
    assert grid_from_spacing([3.070] * 3, C.TRANSPORT_K_FINE[3], (True,) * 3)[0] == math.ceil(
        3.070 / C.TRANSPORT_K_FINE[3])


def test_k2_explicit_cells(crystal):
    """Diamond (3D), graphene (2D) and a chain (1D), with CRYSTAL's formal 500 Å rows: the CRYSTAL
    reader's numpy inverse (d3_config.reciprocal_lengths) and the core rule agree, and so do the grids."""
    np = pytest.importorskip("numpy")
    C, _ = crystal
    a = 3.5448
    cells = {3: [[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]],
             2: [[2.4612, 0.0, 0.0], [-1.2306, 2.131461, 0.0], [0.0, 0.0, 500.0]],
             1: [[2.555, 0.0, 0.0], [0.0, 500.0, 0.0], [0.0, 0.0, 500.0]]}
    for dim, cell in cells.items():
        b = 2 * np.pi * np.linalg.inv(np.asarray(cell, dtype=float)).T        # d3_config.reciprocal_lengths
        recip = [float(x) for x in np.linalg.norm(b, axis=1)[:dim]]
        pbc = tuple(i < dim for i in range(3))
        core = reciprocal_lengths(np.asarray(cell), pbc)
        assert all(math.isclose(core[i], recip[i], rel_tol=1e-9) for i in range(dim)), dim
        assert not _check_parity(C, recip, core), dim


def _suite_outputs(dest):
    outs = sorted(SUITE.rglob("*.out"))
    for xz in sorted(SUITE.rglob("*.out.xz")):
        if xz.with_suffix("").exists():
            continue
        target = dest / xz.relative_to(SUITE).with_suffix("")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(lzma.decompress(xz.read_bytes()))
        outs.append(target)
    return outs


def _parity_over(C, bz, outputs, label):
    t0 = time.monotonic()
    none = compared = 0
    mismatches = []
    for out in outputs:
        recip = C.reciprocal_lengths(str(out))
        if recip is None:
            none += 1
            continue
        st = bz.structure_of(str(out))
        dim = int(st["dim"])
        assert dim == len(recip), out
        pbc = tuple(i < dim for i in range(3))
        core = reciprocal_lengths(st["cell"], pbc)
        far = [i for i in range(dim) if not math.isclose(core[i], recip[i], rel_tol=1e-9)]
        bad = _check_parity(C, recip, core)
        if far or bad:
            mismatches.append((str(out), recip, core, far, bad))
        compared += 1
    secs = time.monotonic() - t0
    print(f"\n[K2 {label}] {len(outputs)} outputs read, {none} without a cell, {compared} compared "
          f"x {len(CONFIGS)} configurations, {secs:.1f} s")
    assert not mismatches, mismatches[:5]
    return len(outputs), none, compared


def test_k2_parity_suite(crystal, isolated_dir):
    C, bz = crystal
    read, none, compared = _parity_over(C, bz, _suite_outputs(isolated_dir), "suite")
    assert compared > 0
    assert compared >= SUITE_COMPARED_FLOOR, (read, none, compared)


def test_k2_parity_corpus(crystal):
    outputs = sorted(CORPUS.glob("*/*.out"))
    if not outputs:
        pytest.skip("no corpus outputs in test/ (bind the corpus read-only to run this part)")
    C, bz = crystal
    read, none, compared = _parity_over(C, bz, outputs, "corpus")
    assert read >= CORPUS_READ_FLOOR
    assert compared > 0
    assert compared >= CORPUS_COMPARED_FLOOR, (read, none, compared)


# ---------------------------------------------------------------------------- K4
CUBIC = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


def test_k4_same_cell_copies_grid_and_shift():
    parent = KMesh(grid=(6, 6, 6), shift=(1, 1, 1), cell=CUBIC, spacing=0.3, gilat=12, rule="code:x")
    child_cell = [[4.0 + 5e-6, 0.0, 0.0], [0.0, 4.0, -5e-6], [0.0, 0.0, 4.0]]
    child, notes = map_kmesh(parent, child_cell, (True, True, True))
    assert child.grid == (6, 6, 6) and child.shift == (1, 1, 1)
    assert child.gilat is None and child.spacing == 0.3
    assert child.cell == tuple(tuple(r) for r in child_cell)
    assert notes and "copied" in notes[0]
    assert any("not carried over" in n for n in notes)            # gilat dropped, and said so


def test_k4_2d_child_of_a_3d_parent_is_forced_on_z():
    parent = KMesh(grid=(6, 6, 6), shift=(1, 1, 1), cell=CUBIC)
    child, notes = map_kmesh(parent, (CUBIC[0], CUBIC[1], (0.0, 0.0, 500.0)), (True, True, False))
    assert child.grid == (6, 6, 1) and child.shift == (1, 1, 0) and child.pbc == (True, True, False)
    assert notes and "copied" in notes[0] and "non-periodic" in notes[0]


def test_k4_different_cell_recomputes_at_the_parent_spacing():
    parent = KMesh(grid=(6, 6, 6), shift=(1, 1, 1), cell=CUBIC, gilat=12)
    s = spacing_of(parent)
    assert math.isclose(s, TWO_PI / 4.0 / 6)
    big = ((8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0))
    child, notes = map_kmesh(parent, big, (True, True, True))
    assert child.grid == (3, 3, 3) and child.shift == (0, 0, 0) and child.gilat is None
    assert child.spacing == s and child.rule.startswith("spacing:")
    assert notes and "recomputed" in notes[0]
    # beyond the 1e-5 Å tolerance is a different cell
    off = ((4.0 + 2e-5, 0.0, 0.0), CUBIC[1], CUBIC[2])
    assert "recomputed" in map_kmesh(parent, off, (True, True, True))[1][0]
    # a 3D child of a 2D parent with the same in-plane vectors is a different cell
    flat = KMesh(grid=(6, 6, 1), cell=(CUBIC[0], CUBIC[1], None), pbc=(True, True, False))
    child, notes = map_kmesh(flat, CUBIC, (True, True, True))
    assert "recomputed" in notes[0] and child.grid == (6, 6, 6)


def test_k4_spacing_without_cell():
    parent = KMesh(grid=(5, 5, 5), spacing=0.25)
    child, notes = map_kmesh(parent, CUBIC, (True, True, True))
    assert child.grid == grid_from_spacing(reciprocal_lengths(CUBIC, (True,) * 3), 0.25, (True,) * 3)
    assert child.spacing == 0.25 and notes
    child, notes = map_kmesh(parent, None, (False, False, False))
    assert child.grid == (1, 1, 1) and notes


def test_k4_parent_without_cell_or_spacing():
    with pytest.raises(ValueError, match="^K4: the parent mesh has no cell or spacing$"):
        map_kmesh(KMesh(grid=(4, 4, 4)), CUBIC, (True, True, True))


def test_spacing_of():
    assert spacing_of(KMesh(grid=(4, 4, 4))) is None
    assert spacing_of(KMesh(grid=(1, 1, 1), pbc=(False,) * 3, cell=CUBIC)) is None
    m = KMesh(grid=(10, 5, 1), pbc=(True, True, False), cell=(CUBIC[0], (0.0, 2.0, 0.0), None))
    assert math.isclose(spacing_of(m), max(TWO_PI / 4.0 / 10, TWO_PI / 2.0 / 5))


# ---------------------------------------------------------------------------- K6 policies
CRYSTAL_WORDS = ("SLAB", "POLYMER", "MOLECULE", "SHRINK", "GUESSP", "NEWK", "BOLTZTRA", "TRANSPORT", "CRYSTAL",
                 "Crystal_d", ".d12", ".d3", ".f9", "IS ", "ISP")


def test_policies_table():
    assert list(POLICIES) == ["scf_density", "inheritance", "transport_spacing", "dftb"]
    for name, pol in POLICIES.items():
        assert isinstance(pol, KPolicy) and pol.name == name and pol.summary
        for word in CRYSTAL_WORDS:
            assert word not in pol.summary, (name, word)
            if word not in ("IS ", "ISP"):
                assert word.lower() not in pol.summary.lower(), (name, word)
    with pytest.raises(TypeError):
        POLICIES["new"] = KPolicy("new", "x")
    with pytest.raises(Exception):
        POLICIES["dftb"].summary = "x"


def test_policy_registry(policy_registry):
    def impl(*a, **k):
        return "ok"

    def other(*a, **k):
        return "other"

    assert all(policy_impl(n) is None for n in POLICIES)
    register_policy_impl("inheritance", impl)
    assert policy_impl("inheritance") is impl
    register_policy_impl("inheritance", impl)                     # the same function again: a no-op
    assert policy_impl("inheritance") is impl
    with pytest.raises(ValueError):
        register_policy_impl("inheritance", other)                # a second, different function
    assert policy_impl("inheritance") is impl
    with pytest.raises(ValueError):
        register_policy_impl("monkhorst", impl)                   # unknown name
    with pytest.raises(ValueError):
        policy_impl("monkhorst")
    with pytest.raises(ValueError):
        register_policy_impl("dftb", "not callable")
    K._reset_policy_impls()
    assert policy_impl("inheritance") is None


# ---------------------------------------------------------------------------- static rules
def test_kmesh_py_is_stdlib_only_and_code_neutral():
    src = KMESH_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)
    top = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            top.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            top.add(n.module.split(".")[0])
    assert top <= {"__future__", "math", "operator", "dataclasses", "types", "typing"}, top
    for n in ast.walk(tree):                                   # nothing else, not even inside functions
        if isinstance(n, (ast.Import, ast.ImportFrom)) and n not in tree.body:
            mod = n.module if isinstance(n, ast.ImportFrom) else n.names[0].name
            assert mod == "mace.core.structure", mod       # the TYPE_CHECKING import only
    for word in ("SLAB", "POLYMER", "MOLECULE", "SHRINK", "GUESSP", "NEWK", ".d12", ".d3", ".f9", "Crystal_d"):
        assert word not in src, word
