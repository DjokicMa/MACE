"""A1, the unit half: the spring model gives exactly what it gave before the
Clean tiers existed (positions, cell and step counts hashed on the code just before the Clean tiers), from
clean() and from the pool job, and the pool job now carries the charge."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

import preopt_fixtures as F  # noqa: E402
from preopt_fixtures import preopt_sandbox  # noqa: E402,F401  (autouse: temp root, XDG dirs)


# T0's positions of the two cases that move: the run on dev-amd20 (AVX2) whose bytes give T0's digests (each test checks
# that again). Where a CPU's SIMD paths give other bytes (MKL's and numpy's AVX-512 paths on dev-intel18 and dev-amd24:
# 8.9e-16 and 1.1e-14 Angstrom after 42 and 119 FIRE steps), the run is compared with them at 1e-9 Angstrom, the bound
# the pool job's twin below uses.
T0_POS = {
    "MgO_rattled": [
        ("-0x1.548301086df0ap-7", "-0x1.83f69b111559cp-7", "-0x1.a7ee82b1a2793p-7"),
        ("-0x1.56537d79df7f0p-7", "0x1.0c0c6b62678e2p+1", "0x1.0be61dfdfc3b3p+1"),
        ("0x1.0c3b8cf4ff428p+1", "-0x1.820e2d9f32c2cp-7", "0x1.0be81f1a08b50p+1"),
        ("0x1.0c3909167a835p+1", "0x1.0c0dbbdf94d36p+1", "-0x1.a744c9e11007cp-7"),
        ("0x1.0c3bbd0bcf6b5p+1", "0x1.0c0e5776e04adp+1", "0x1.0bea29eafb148p+1"),
        ("0x1.0c3cd20874423p+1", "-0x1.84a0a6cc6fbc6p-7", "-0x1.a9f671eb02db6p-7"),
        ("-0x1.581e9d7e811c6p-7", "0x1.0c0d347f44b01p+1", "-0x1.ab2b62d01f07ap-7"),
        ("-0x1.569b40e010570p-7", "-0x1.8567a22ce4e4ep-7", "0x1.0be9c66ff9a41p+1"),
    ],
    "FSI_box": [
        ("0x1.ddc4c3ddaf148p+2", "0x1.d43169640e016p+2", "0x1.e037847e0f360p+2"),
        ("0x1.28b27ad76fd5dp+3", "0x1.ce9ece355d570p+2", "0x1.df7814e965149p+2"),
        ("0x1.6a26874437e8fp+2", "0x1.d9dafc03fd906p+2", "0x1.e0c42bb725c14p+2"),
        ("0x1.295136c6cff28p+3", "0x1.02d4db1435da3p+3", "0x1.1f069bb0521a2p+3"),
        ("0x1.2982c87472a75p+3", "0x1.122a149014043p+3", "0x1.9b6dd7e804158p+2"),
        ("0x1.4a3ce086a820cp+3", "0x1.843f42d61f4ddp+2", "0x1.c4a7db4703cedp+2"),
        ("0x1.54e6b815e2b1ep+2", "0x1.cfd9945805f2ep+2", "0x1.25d3aabefdb18p+3"),
        ("0x1.3e5ace7d2b142p+2", "0x1.a6f00b3b46369p+2", "0x1.8a5b6977fdc65p+2"),
        ("0x1.795cdb66290e4p+2", "0x1.1f16a30a79008p+3", "0x1.cb76f3a993a33p+2"),
    ],
}


@pytest.mark.parametrize("name", list(F.T0))
def test_clean_springs_matches_t0(name):
    from mace.gui import clean as C
    atoms = F.t0_structures()[name]
    if F.T0[name] is None:
        with pytest.raises(C.NothingToClean):
            C.clean(atoms, time_limit=60)
        return
    res = C.clean(atoms, time_limit=60)
    assert res["converged"]
    steps, digest = F.T0[name]
    assert res["steps"] == steps
    if F.t0_env_matches() and F.spring_hash(res["atoms"], res["steps"]) != digest:
        ref = res["atoms"].copy()
        ref.positions = np.array([[float.fromhex(x) for x in row] for row in T0_POS[name]])
        assert F.spring_hash(ref, steps) == digest            # T0's own positions
        assert np.abs(res["atoms"].positions - ref.positions).max() < 1e-9


@pytest.mark.parametrize("name", ["MgO_rattled", "FSI_box"])
def test_clean_job_springs_matches_t0(name):
    from mace.gui import builders as B
    atoms = F.t0_structures()[name]
    out = B.clean_job(cell=atoms.cell.array, frac=atoms.get_scaled_positions(wrap=False), numbers=atoms.numbers,
                      time_limit=60)
    rep = out["report"]
    assert rep["converged"] and rep["steps"] == F.T0[name][0]
    if F.t0_env_matches():
        from ase import Atoms
        a = Atoms(numbers=out["numbers"], cell=out["cell"], scaled_positions=out["frac"], pbc=True)
        ref = __import__("mace.gui.clean", fromlist=["clean"]).clean(atoms, time_limit=60)["atoms"]
        assert np.abs(a.positions - ref.positions).max() < 1e-9


def test_clean_job_records_the_charge():
    from mace.gui import builders as B
    atoms = F.fsi_box()
    out = B.clean_job(cell=atoms.cell.array, frac=atoms.get_scaled_positions(), numbers=atoms.numbers,
                      time_limit=60, charge=2, uhf=1)
    assert out["report"]["charge"] == 2 and out["report"]["uhf"] == 1
    plain = B.clean_job(cell=atoms.cell.array, frac=atoms.get_scaled_positions(), numbers=atoms.numbers, time_limit=60)
    assert plain["report"]["charge"] == 0
    assert np.asarray(out["frac"]).tobytes() == np.asarray(plain["frac"]).tobytes()     # springs ignore it


def test_adapter_factory_gets_options_and_is_closed():
    from mace.gui import clean as C

    class Stub(C.SpringModel):
        closed = 0

        def close(self):
            Stub.closed += 1
    seen = {}

    def factory(atoms, **opts):
        seen.update(opts)
        return Stub(C.bonded_pairs(atoms))
    C.ADAPTERS["stub-test"] = factory
    try:
        res = C.clean(F.rattled_mgo(), method="stub-test", calc_opts={"charge": -1}, time_limit=60)
        assert seen == {"charge": -1} and Stub.closed == 1 and res["method"] == "stub-test"

        def boom(atoms, **opts):
            s = Stub(C.bonded_pairs(atoms))
            s.calculate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("calc failed"))
            return s
        C.ADAPTERS["stub-test"] = boom
        with pytest.raises(RuntimeError):
            C.clean(F.rattled_mgo(), method="stub-test", time_limit=60)
        assert Stub.closed == 2                      # closed on the failure path too
    finally:
        C.ADAPTERS.pop("stub-test", None)
