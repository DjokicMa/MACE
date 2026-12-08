"""Tests for ``mace/core/structure.py`` and ``mace/core/dimensionality.py`` (CORE §1, §2, §10.3)."""
import dataclasses
import json
import lzma
import math
from pathlib import Path

import pytest

from helpers import CORPUS, REPO_ROOT
from mace.core import dimensionality
from mace.core.dimensionality import (DIM_LABELS, NEUTRAL_LABELS, pbc_for, periodicity_from)
from mace.core.identity import approx_equal, canonical_json, structure_fingerprint
from mace.core.structure import (PROVENANCE_KEYS, REPLAY_CLASSES, BuildRecord, Structure,
                                 StructureError, SymmetryHint)
from mace.core import structure as structure_mod

T, F = True, False
A2 = (3.0, 0.0, 0.0)
B2 = (1.0, 2.5, 0.0)
C3 = (0.0, 0.0, 4.0)


def slab(**kw):
    base = dict(numbers=(6, 8), positions=((0.5, 0.25, 1.0), (1.5, 1.25, 2.0)),
                lattice=(A2, B2, None))
    base.update(kw)
    return Structure(**base)


def rebuild(s, **over):
    """``from_cell`` of a record's own cell, carrying every other field."""
    fields = {f.name: getattr(s, f.name) for f in dataclasses.fields(s)
              if f.name not in ("numbers", "positions", "lattice")}
    fields.update(over)
    return Structure.from_cell(s.numbers, s.positions, s.lattice, pbc=s.pbc, **fields)


# --- dimensionality ---------------------------------------------------------------------------------

def test_labels_and_pbc_for():
    assert DIM_LABELS[3] == "CRYSTAL" and set(DIM_LABELS) == set(NEUTRAL_LABELS) == {0, 1, 2, 3}
    assert NEUTRAL_LABELS[2] == "2D"
    assert structure_mod.DIM_LABELS is dimensionality.DIM_LABELS
    assert pbc_for(3) == (T, T, T) and pbc_for(2) == (T, T, F)
    assert pbc_for(1) == (T, F, F) and pbc_for(0) == (F, F, F)
    for bad in (4, -1, True, 2.0, None):
        with pytest.raises(ValueError):
            pbc_for(bad)


def test_periodicity_from_carried_wins_without_reading():
    def raising():
        raise AssertionError("read must not be called")
    assert periodicity_from(2, read=raising) == (2, "carried")
    assert periodicity_from(0, read=raising) == (0, "carried")
    assert periodicity_from(None, read=lambda: 1) == (1, "read")
    assert periodicity_from(None, read=lambda: None) == (None, "unknown")
    assert periodicity_from(None) == (None, "unknown")


# --- I1 ---------------------------------------------------------------------------------------------

def test_i1_from_ase_needs_pbc_and_the_given_pbc_wins():
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms("CO", positions=[(0, 0, 0), (1.1, 0, 0)], cell=[4, 4, 20], pbc=True)
    with pytest.raises(TypeError):
        Structure.from_ase(atoms)
    s = Structure.from_ase(atoms, pbc=(T, T, F))
    assert s.periodicity == 2 and s.pbc == (T, T, F) and s.lattice[2] is None
    with pytest.raises(TypeError):
        Structure.from_cell((6,), ((0.0, 0.0, 0.0),), None)


# --- I2 ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pattern,ok", [
    ((T, T, T), True), ((T, T, F), True), ((T, F, F), True), ((F, F, F), True),
    ((F, T, T), False), ((T, F, T), False), ((F, F, T), False), ((F, T, F), False)])
def test_i2_lattice_none_patterns(pattern, ok):
    vecs = ((3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0))
    lattice = tuple(v if p else None for v, p in zip(vecs, pattern))
    if ok:
        s = Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),), lattice=lattice)
        assert s.pbc == pattern and s.periodicity == sum(pattern)
    else:
        with pytest.raises(StructureError, match="^I2: "):
            Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),), lattice=lattice)


def test_i2_orientation_tolerances():
    with pytest.raises(StructureError, match="^I2: "):
        slab(lattice=((3.0, 0.0, 1e-3), B2, None))
    slab(lattice=((3.0, 0.0, 1e-7), B2, None))            # inside 1e-6 Å: accepted
    with pytest.raises(StructureError, match="^I2: "):
        slab(lattice=((-3.0, 0.0, 0.0), B2, None))
    with pytest.raises(StructureError, match="^I2: "):
        slab(lattice=(A2, (1.0, -2.5, 0.0), None))
    with pytest.raises(StructureError, match="^I2: "):
        Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),), lattice=((0.0, 2.0, 0.0), None, None))
    with pytest.raises(StructureError, match="^I2: "):
        Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),), lattice=(A2, (6.0, 0.0, 0.0), C3))
    # 3D cells keep any orientation
    s = Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),),
                  lattice=((0.0, 2.0, 2.0), (2.0, 0.0, 2.0), (2.0, 2.0, 0.0)))
    assert rebuild(s) == s


def test_i2_slab_with_vacuum_along_x_is_permuted_and_rotated():
    # The slab of slab() with its axes relabeled x->y, y->z, z->x (exact rotation).
    def r(v):
        return (v[2], v[0], v[1])
    s0 = slab()
    cell = ((15.0, 0.0, 0.0), r(A2), r(B2))
    s = Structure.from_cell(s0.numbers, [r(p) for p in s0.positions], cell, pbc=(F, T, T))
    keys = [k for k, _ in s.provenance]
    assert keys == ["frame_permutation", "frame_rotation"]
    assert dict(s.provenance)["frame_permutation"] == "1,2,0"
    assert json.loads(dict(s.provenance)["frame_rotation"]) == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                                                               [1.0, 0.0, 0.0]]
    assert s.lattice == s0.lattice and s.positions == s0.positions
    assert structure_fingerprint(s) == structure_fingerprint(s0)


def test_i2_general_rotation_gives_the_canonical_slab():
    th = 0.7
    rot = ((math.cos(th), -math.sin(th), 0.0), (0.0, 0.0, -1.0), (math.sin(th), math.cos(th), 0.0))

    def r(v):
        return tuple(sum(rot[i][k] * v[k] for k in range(3)) for i in range(3))
    s0 = slab(velocities=((0.01, 0.0, 0.0), (0.0, 0.02, 0.0)))
    s = Structure.from_cell(s0.numbers, [r(p) for p in s0.positions], [r(A2), r(B2), None], pbc=(T, T, F),
                            velocities=[r(v) for v in s0.velocities])
    assert [k for k, _ in s.provenance] == ["frame_rotation"]
    assert approx_equal(dataclasses.replace(s, provenance=()), s0, tol=1e-12)


def test_i2_chain_along_z_ends_along_x():
    s = Structure.from_cell((6, 6), [(0.0, 0.0, 0.0), (0.1, 0.0, 1.2)], [None, None, (0.0, 0.0, 2.5)],
                            pbc=(F, F, T))
    assert s.lattice[0] == (2.5, 0.0, 0.0) and s.lattice[1:] == (None, None)
    assert dict(s.provenance)["frame_permutation"] == "2,0,1"
    assert "frame_rotation" in dict(s.provenance)
    assert approx_equal(s.positions[1], (1.2, 0.0, -0.1), tol=1e-12)
    assert rebuild(s) == s


def test_from_cell_requires_periodic_rows_and_ignores_the_others():
    with pytest.raises(StructureError, match="^I2: "):
        Structure.from_cell((1,), [(0, 0, 0)], [A2, None, None], pbc=(T, T, F))
    s = Structure.from_cell((1,), [(0, 0, 0)], [A2, B2, (9.0, 9.0, 9.0)], pbc=(T, T, F))
    assert s.lattice == (A2, B2, None)
    m = Structure.from_cell((1,), [(0, 0, 0)], None, pbc=(F, F, F))
    assert m.lattice == (None, None, None) and m.positions == ((0.0, 0.0, 0.0),)
    with pytest.raises(StructureError, match="^I2: "):
        Structure.from_cell((1,), [(0, 0, 0)], None, pbc=(T, F, F))


def test_idempotence_and_approx_equal_after_rotation():
    s0 = slab()
    assert rebuild(s0) == s0
    turned = Structure.from_cell(s0.numbers, [(-p[0], -p[1], p[2]) for p in s0.positions],
                                 [(-3.0, 0.0, 0.0), (-1.0, -2.5, 0.0), None], pbc=(T, T, F))
    assert "frame_rotation" in dict(turned.provenance)
    assert rebuild(turned) == turned
    assert approx_equal(turned.positions, s0.positions, tol=1e-12)


# --- I3 ---------------------------------------------------------------------------------------------

def test_i3_vacuum_is_not_stored():
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms("BN", positions=[(0, 0, 10.0), (1.25, 0.72, 11.5)],
                      cell=[(2.5, 0, 0), (1.25, 2.165, 0), (0, 0, 20.0)], pbc=True)
    s = Structure.from_ase(atoms, pbc=(T, T, F))
    assert s.lattice[2] is None
    before = s.to_dict()
    boxed = s.to_ase(vacuum=15)
    assert boxed.cell[2][2] == pytest.approx(1.5 + 15)
    assert list(boxed.pbc) == [T, T, F]
    assert s.to_dict() == before
    plain = s.to_ase()
    assert list(plain.cell[2]) == [0.0, 0.0, 0.0]
    assert not any(f.name in ("vacuum", "box") for f in dataclasses.fields(Structure))


def test_to_ase_without_ase_says_so(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *args, **kw):
        if name == "ase" or name.startswith("ase."):
            raise ImportError("no ase")
        return real(name, *args, **kw)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="ASE is needed for this step"):
        slab().to_ase()


# --- I4, I5, I7 -------------------------------------------------------------------------------------

def test_i4_atomic_numbers():
    for z in (0, 119, -1):
        with pytest.raises(StructureError, match="^I4: "):
            Structure(numbers=(z,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    assert Structure(numbers=(118,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None)).n_sites == 1
    with pytest.raises(StructureError, match="^I4: "):
        Structure(numbers=(True,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))


def test_i4_from_ase_rejects_dummy_atoms():
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms(numbers=[0, 6], positions=[(0, 0, 0), (1, 0, 0)])
    with pytest.raises(StructureError, match="^I4: "):
        Structure.from_ase(atoms, pbc=(F, F, F))


def test_i5_symmetry_hint():
    with pytest.raises(StructureError, match="^I5: "):
        SymmetryHint(space_group=231)
    # point groups: CRYSTAL23 manual Appendix A.4 lists 47
    for kw in ({"layer_group": 81}, {"rod_group": 0}, {"point_group": 48}, {"space_group": 2.0}):
        with pytest.raises(StructureError, match="^I5: "):
            SymmetryHint(**kw)
    hint = SymmetryHint(space_group=227, source="spglib 1e-3 Å")
    s = slab(symmetry=hint)
    assert s.positions == slab().positions and s.symmetry is hint
    assert SymmetryHint.from_dict(json.loads(canonical_json(hint.to_dict()))) == hint
    assert SymmetryHint.from_dict({}) == SymmetryHint()


@pytest.mark.parametrize("field,value", [
    ("labels", ("C1",)), ("magmoms", (1.0, 0.0, 0.0)), ("velocities", ((0.0, 0.0, 0.0),)),
    ("groups", ("a", "b", "c"))])
def test_i7_per_site_lengths(field, value):
    with pytest.raises(StructureError, match="^I7: "):
        slab(**{field: value})


def test_i7_other_checks():
    with pytest.raises(StructureError, match="^I7: "):
        slab(bonds=((1, 1, 1.0),))
    s3 = Structure(numbers=(1, 1, 1, 1), positions=((0.0, 0.0, 0.0),) * 4, lattice=(None, None, None))
    with pytest.raises(StructureError, match="^I7: "):
        dataclasses.replace(s3, bonds=((3, 3, 1.0),))
    with pytest.raises(StructureError, match="^I7: "):
        dataclasses.replace(s3, bonds=((2, 4, 1.0),))
    assert dataclasses.replace(s3, bonds=((0, 3, 1.5),)).bonds == ((0, 3, 1.5),)
    with pytest.raises(StructureError, match="^I7: "):
        slab(positions=((math.nan, 0.0, 0.0), (1.0, 1.0, 1.0)))
    with pytest.raises(StructureError, match="^I7: "):
        slab(magmoms=(math.inf, 0.0))
    with pytest.raises(StructureError, match="^I7: "):
        slab(positions=((0.0, 0.0, 0.0),))
    with pytest.raises(StructureError, match="^I7: "):
        slab(n_unpaired=-1)
    with pytest.raises(StructureError, match="^I7: "):
        slab(provenance=(("nonsense", "x"),))
    with pytest.raises(StructureError, match="^I7: "):
        slab(origin=BuildRecord(building_blocks=("a",), site_block=(0,)))
    assert slab(origin=BuildRecord(building_blocks=("a",), site_block=(0, -1))).origin.site_block == (0, -1)


def test_provenance_keys_and_with_provenance():
    assert "frame_method" in PROVENANCE_KEYS and "frame_discarded" in PROVENANCE_KEYS
    assert len(set(PROVENANCE_KEYS)) == len(PROVENANCE_KEYS)
    s = slab().with_provenance(("code", "crystal"), ("file", "x.out"))
    s2 = s.with_provenance(("frame", "final"))
    assert s2.provenance == (("code", "crystal"), ("file", "x.out"), ("frame", "final"))
    assert s.provenance == (("code", "crystal"), ("file", "x.out"))
    assert hash(s2) == hash(s2)


# --- C3b --------------------------------------------------------------------------------------------

def test_c3b_numpy_through_from_ase_and_bare_constructor():
    np = pytest.importorskip("numpy")
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms(numbers=np.array([6, 8], dtype=np.int64),
                      positions=np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float64))
    s = Structure.from_ase(atoms, pbc=(F, F, F))
    assert all(type(z) is int for z in s.numbers)
    assert all(type(x) is float for p in s.positions for x in p)
    assert s.magmoms == () and s.velocities == () and s.labels == ()
    with pytest.raises(StructureError, match="^I4: "):
        Structure(numbers=(np.int64(6),), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    with pytest.raises(StructureError, match="^I7: "):
        Structure(numbers=(6,), positions=((np.float64(0.0), 0.0, 0.0),), lattice=(None, None, None))
    with pytest.raises(StructureError):
        Structure(numbers=[6], positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))


def test_from_ase_reads_arrays_only_when_present_and_round_trips_them():
    ase = pytest.importorskip("ase")
    s0 = Structure.from_cell((26, 26), [(0, 0, 0), (1.4, 1.4, 1.4)],
                             [(2.8, 0, 0), (0, 2.8, 0), (0, 0, 2.8)], pbc=(T, T, T),
                             labels=("Fe1", "Fe2"), magmoms=(2.2, -2.2), groups=("r1", "r1"),
                             velocities=((0.01, -0.02, 0.0), (0.0, 0.0, 0.005)))
    atoms = s0.to_ase()
    assert atoms.has("initial_magmoms") and atoms.has("momenta")
    back = Structure.from_ase(atoms, pbc=s0.pbc)
    assert approx_equal(back, s0, tol=1e-12)
    bare = Structure.from_ase(ase.Atoms("Fe2", positions=[(0, 0, 0), (1, 1, 1)]), pbc=(F, F, F))
    assert bare.magmoms == () and bare.labels == () and bare.groups == () and bare.velocities == ()


# --- BuildRecord ------------------------------------------------------------------------------------

def test_build_record_invariants_and_round_trip():
    assert REPLAY_CLASSES == ("exact", "tolerance", "stored")
    recipe = canonical_json({"kind": "supercell", "params": {"n": [2, 2, 1]}, "seed": 1})
    rec = BuildRecord(material_class="MOF/ZIF", topology="sod", building_blocks=("Zn", "mIm"),
                      site_block=(0, 1, -1), modifications=("supercell 2x2x1",), tool="mace-builder 1.1.7",
                      parent="abc", recipe=recipe, variant="v1", provenance=(("source_license", "CC-BY"),))
    assert rec.recipe_dict() == {"kind": "supercell", "params": {"n": [2, 2, 1]}, "seed": 1}
    assert BuildRecord().recipe_dict() == {}
    assert BuildRecord.from_dict(json.loads(canonical_json(rec.to_dict()))) == rec
    for bad in ('{"seed":1,"kind":"x"}', '{"kind":"x","seed":NaN}', '{"kind": "x"}', '[1]',
                '{"params":{}}', '{"kind":"x","other":1}', "not json"):
        with pytest.raises(ValueError, match="^B1: "):
            BuildRecord(recipe=bad)
    with pytest.raises(ValueError, match="^B2: "):
        BuildRecord(building_blocks=("a",), site_block=(1,))
    with pytest.raises(ValueError, match="^B2: "):
        BuildRecord(building_blocks=("a",), site_block=(-2,))
    with pytest.raises(ValueError, match="^B3: "):
        BuildRecord(variant="")


def test_structure_dict_round_trip_with_origin_and_provenance():
    rec = BuildRecord(building_blocks=("a",), site_block=(0, -1), recipe=canonical_json({"kind": "k"}))
    s = slab(labels=("C1", "O1"), magmoms=(0.5, -0.5), charge=-1, n_unpaired=1,
             symmetry=SymmetryHint(layer_group=3, source="parent hint"), velocities=((0.0, 0.1, 0.0),) * 2,
             groups=("m1", "m1"), bonds=((0, 1, 2.0),), origin=rec,
             provenance=(("code", "crystal"), ("frame", "final")))
    d = json.loads(canonical_json(s.to_dict()))
    assert Structure.from_dict(d) == s
    m = Structure(numbers=(1,), positions=((0.0, 0.0, 0.0),), lattice=(None, None, None))
    assert Structure.from_dict(json.loads(canonical_json(m.to_dict()))) == m


def test_fingerprint_on_structures():
    s = slab()
    fp = structure_fingerprint(s)
    assert structure_fingerprint(s.with_provenance(("code", "crystal"))) == fp
    moved = dataclasses.replace(s, positions=((0.5 + 1e-9, 0.25, 1.0), s.positions[1]))
    assert structure_fingerprint(moved) != fp
    assert structure_fingerprint(dataclasses.replace(s, charge=1)) != fp


# --- the round trip over every final geometry -------------------------------------------------------

def _round_trip_counts(named_texts):
    """Run final_structure -> from_cell -> to_ase/from_ase and idempotence; return the counts."""
    from ase.data import atomic_numbers
    from mace.utils.ion_fragments import final_structure
    counts = {"read": 0, "none": 0, "skipped_no_true_z": 0, "passed": 0}
    failures = []
    for name, text in named_texts:
        counts["read"] += 1
        d = final_structure(text)
        if d is None:
            counts["none"] += 1
            continue
        numbers = [atomic_numbers.get(sym, 0) for sym in d["symbols"]]
        if not all(1 <= z <= 118 for z in numbers):
            counts["skipped_no_true_z"] += 1
            continue
        pbc = tuple(i in d["periodic_dirs"] for i in range(3))
        try:
            s = Structure.from_cell(numbers, d["xyz"], d["cell"], pbc=pbc)
            back = Structure.from_ase(s.to_ase(), pbc=s.pbc)
            ok = approx_equal(back, s, tol=1e-10) and rebuild(s) == s
        except (StructureError, ValueError) as exc:
            failures.append("%s: %s" % (name, exc))
            continue
        if ok:
            counts["passed"] += 1
        else:
            failures.append("%s: round trip differs" % name)
    return counts, failures


# Recorded results (the reader returned a geometry for this many outputs); a lower count means the reader regressed.
SUITE_PASSED_FLOOR = 36
CORPUS_PASSED_FLOOR = 475


def test_round_trip_every_suite_final_geometry(isolated_dir, capsys):
    pytest.importorskip("ase")
    files = sorted(p for p in (REPO_ROOT / "examples" / "suite").rglob("*.out*")
                   if p.name.endswith((".out", ".out.xz")))
    assert len(files) >= 50

    def texts():
        for p in files:
            if p.name.endswith(".xz"):
                dest = isolated_dir / p.name[:-3]
                dest.write_bytes(lzma.decompress(p.read_bytes()))
                yield p.name, dest.read_text(errors="replace")
                dest.unlink()
            else:
                yield p.name, p.read_text(errors="replace")
    counts, failures = _round_trip_counts(texts())
    with capsys.disabled():
        print("\n[suite round trip] %s" % counts)
    assert not failures, failures[:10]
    assert counts["read"] == len(files) and counts["passed"] >= SUITE_PASSED_FLOOR


def test_round_trip_every_corpus_final_geometry(capsys):
    pytest.importorskip("ase")
    files = sorted(CORPUS.glob("*/*.out")) if CORPUS.is_dir() else []
    if not files:
        pytest.skip("test/ corpus outputs not present")
    counts, failures = _round_trip_counts((str(p.relative_to(CORPUS)), p.read_text(errors="replace"))
                                          for p in files)
    with capsys.disabled():
        print("\n[corpus round trip] %s" % counts)
    assert counts["read"] >= 700
    assert not failures, failures[:10]
    assert counts["passed"] >= CORPUS_PASSED_FLOOR
