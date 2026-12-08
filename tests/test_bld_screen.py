"""The screening funnel's core (BUILDER §9 BK67-BK73, §15.10; storage §7 option R): ``mace.builder.screen`` and
``mace.builder.kinds.screen``.

Independent sources (V2):
- duplicate verdicts: the test's own spglib call on every pair of candidates (formula, space group, Wyckoff letters,
  volume per atom within 1 %: BK67's rule recomputed here), and for molecules the sorted interatomic distances
  computed here with numpy (rigid motions keep them); the candidates' duplicates are made by construction (a
  rotated and translated copy);
- ``StructureMatcher`` verdicts: pymatgen itself, run by the test (differential);
- energies per atom: the test's own stub calculator on the screened geometry, its total divided by ``len(atoms)``;
  no MLIP energy is compared with a DFT number;
- the device: decision 48 and ``mace.gui.resources.gpu_device`` (the live reader), as ``test_bld_registry`` does;
- refusal texts: the contract's (BUILDER §15.10, BK68 verbatim).

Every periodicity has its fake candidate set (a cell, a slab, a chain, a molecule): the enumerating kinds below,
run through ``mace.builder.jobs.run`` (the job protocol of §8) into a job folder.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mace.builder.base import BuilderKind, Placement

REPO_ROOT = Path(__file__).resolve().parents[1]
_HERE = "test_bld_screen:"


# --- the fake candidate sets (BK59: a deterministic order) ------------------------------------------------------

def _rot(axis, deg):
    import numpy as np
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k


def _moved(numbers, positions, rows, pbc, axis, deg, shift):
    """The same structure turned by ``deg`` about ``axis`` and moved by ``shift`` (a rigid motion)."""
    import numpy as np
    r = _rot(axis, deg)
    pos = (np.asarray(positions, float) @ r.T + np.asarray(shift, float)).tolist()
    cell = [None if v is None else (np.asarray(v, float) @ r.T).tolist() for v in rows]
    return numbers, pos, cell, pbc


def _sets():
    """periodicity -> [(numbers, positions, cell rows, pbc)]: a structure, its rotated and translated copy, and
    distinct ones of the same formula."""
    def frac(rows, f):
        return [[sum(f[k] * rows[k][j] for k in range(3)) for j in range(3)] for f in f]
    cubic = lambda a: [[a, 0, 0], [0, a, 0], [0, 0, a]]     # noqa: E731
    out = {}
    c = cubic(3.0)
    base3 = ([11, 17], frac(c, [[0, 0, 0], [0.5, 0.5, 0.5]]), c, (True,) * 3)
    out[3] = [base3, _moved(*base3, axis=(1, 1, 0.3), deg=37.0, shift=(0.4, -0.2, 0.9)),
              ([11, 17], frac(cubic(3.3), [[0, 0, 0], [0.5, 0.5, 0.5]]), cubic(3.3), (True,) * 3),
              ([11] * 4 + [17] * 4, frac(cubic(5.0), [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0],
                                                      [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]),
               cubic(5.0), (True,) * 3)]                              # rock salt: the same formula, Fm-3m
    h = [[2.5, 0, 0], [-1.25, 2.5 * math.sqrt(3) / 2, 0], None]
    hp = lambda a: [[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], None]     # noqa: E731

    def bn(rows):
        a1, a2 = rows[0], rows[1]
        return [[0.0, 0.0, 0.0], [(a1[j] + 2 * a2[j]) / 3 for j in range(3)]]
    base2 = ([5, 7], bn(h), h, (True, True, False))
    out[2] = [base2, _moved(*base2, axis=(0, 0, 1), deg=30.0, shift=(0.3, 0.7, 1.1)),
              ([5, 7], bn(hp(2.7)), hp(2.7), (True, True, False)),
              ([5, 7], [[0.0, 0.0, 0.0], [0.6, 0.9, 0.4]], h, (True, True, False))]
    ch = [[3.2, 0, 0], None, None]
    base1 = ([3, 1], [[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]], ch, (True, False, False))
    out[1] = [base1, _moved(*base1, axis=(1, 0, 0), deg=50.0, shift=(0.5, 0.3, -0.4)),
              ([3, 1], [[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]], [[3.6, 0, 0], None, None], (True, False, False)),
              ([3, 1], [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], ch, (True, False, False))]
    w = [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]
    base0 = ([8, 1, 1], w, [None, None, None], (False,) * 3)
    out[0] = [base0, _moved(*base0, axis=(0.2, 1, 0.5), deg=71.0, shift=(1.0, -2.0, 0.5)),
              ([8, 1, 1], [[0.0, 0.0, 0.0], [0.9, 0.4, 0.0], [-0.9, 0.4, 0.0]], [None, None, None], (False,) * 3),
              ([2, 2], [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], [None, None, None], (False,) * 3)]  # He: the stub fails
    return out


def _cands(periodicity):
    def fn(source, values, *, ctx=None, seed=None):
        from mace.core.structure import Structure
        for k, (numbers, pos, rows, pbc) in enumerate(_sets()[periodicity]):
            yield Structure.from_cell(numbers, pos, rows, pbc=pbc), {"k": k, "label": f"c{k}"}
    return fn


cands3, cands2, cands1, cands0 = (_cands(p) for p in (3, 2, 1, 0))


def cands_estimate(source, values):
    from mace.builder.base import Estimate
    return Estimate(n_atoms=None, count=4)

FAKE_KINDS = tuple(BuilderKind(id=f"fakescreen.c{p}d", title=f"Fake {p}D candidates", group="enumerate",
                               fn=f"{_HERE}cands{p}", estimate=_HERE + "cands_estimate", produces=(p,),
                               enumerates=True,
                               placement=Placement("Build", order=950 + p, when="always")) for p in (3, 2, 1, 0))
PERIODS = (3, 2, 1, 0)


def _reg():
    from mace.builder import Registry
    from mace.builder.kinds import screen as SK
    return Registry(SK.KINDS + FAKE_KINDS)


def _job(tmp_path, p):
    pytest.importorskip("ase")                       # the candidate files are written and read with ASE
    from mace.builder import jobs
    reg = _reg()
    out = tmp_path / f"job{p}"
    res = jobs.run(reg.get(f"fakescreen.c{p}d"), out=out, registry=reg)
    assert res["status"] == "done" and res["count"] == len(_sets()[p])
    return out


def _file(path):
    return {"path": str(path)}


def _index(report):
    return [json.loads(x) for x in Path(report["index"]).read_text(encoding="utf-8").splitlines() if x]


# --- (A) 1: declarations -------------------------------------------------------------------------------------

def test_kinds_module_imports_alone():
    code = ("import sys; import importlib, mace.builder; before = set(sys.modules); "
            "K = importlib.import_module('mace.builder.kinds.screen'); "
            "bad = sorted(m for m in set(sys.modules) - before if m.split('.')[0] in ('ase', 'spglib', 'pymatgen', "
            "'numpy') or m.startswith(('mace.preopt', 'mace.database', 'mace.builder.screen'))); "
            "print(len(K.KINDS), bad)")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"}, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "4 []"


def test_declarations():
    from mace.builder.kinds import screen as SK
    by = {k.id: k for k in SK.KINDS}
    assert list(by) == ["screen.dedupe", "screen.dedupe_matcher", "screen.mlip", "screen.rank"]
    want = {"screen.dedupe": ("Remove duplicates (spglib)", "dedupe", 10, "exact", False, None),
            "screen.dedupe_matcher": ("Remove duplicates (pymatgen StructureMatcher)", "dedupe_matcher", 20, "exact",
                                      False, None),
            "screen.mlip": ("MLIP pre-screen", "mlip", 30, "stored", True, "mace.builder.screen:on_finish"),
            "screen.rank": ("Rank screened candidates", "rank", 40, "exact", False, None)}
    for kid, (title, fn, order, replay, gpu, fin) in want.items():
        k = by[kid]
        assert (k.title, k.fn, k.replay, k.gpu, k.on_finish) == (title, "mace.builder.screen:" + fn, replay, gpu, fin)
        assert (k.group, k.accepts, k.produces, k.pool) == ("screen", (), (), True)
        assert (k.placement.category, k.placement.order, k.placement.when) == ("Build: Screen", order, "always")
    assert "spglib" in by["screen.dedupe"].components and "pymatgen" in by["screen.dedupe_matcher"].components
    keys = {k.id: {s.key: s for s in k.params} for k in SK.KINDS}
    assert keys["screen.mlip"]["screen.model"].choices_fn == "mace.builder.licenses:model_choices"
    assert keys["screen.mlip"]["screen.model"].default is None
    assert keys["screen.mlip"]["screen.step"].choices == ("OPT", "SP")
    assert keys["screen.rank"]["rank.by"].choices == ("mlip_energy_per_atom", "mlip_volume_change", "mlip_max_force")
    assert (keys["screen.dedupe"]["dedupe.symprec"].default, keys["screen.dedupe"]["dedupe.volume_tol"].default) == \
        (0.001, 0.01)


def test_refusal_texts_and_keys():
    from mace.builder import screen as S
    assert S.MIXED_METHODS == "energies from different methods are never compared: rank one method at a time"
    assert S.NOT_A_JOB == "{path} is not an enumeration job or a screen index"
    assert S.JOB_RUNNING == "The job in {path} is still running; wait for it or cancel it first"
    assert S.NOTHING_TO_RANK == "No candidate survived the screen; nothing to rank"
    assert S.SCREEN_KEYS == ("mlip_energy_per_atom", "mlip_rank", "mlip_volume_change", "mlip_max_force",
                             "screen_deduped_as")


# --- the test's own duplicate rule (BK67, recomputed) ----------------------------------------------------------

def _key(atoms, periodic):
    import numpy as np
    import spglib
    z = [int(x) for x in atoms.numbers]
    formula = tuple(sorted((e, z.count(e)) for e in set(z)))
    g = math.gcd(*[n for _, n in formula])
    formula = tuple((e, n // g) for e, n in formula)
    if not periodic:
        pos = np.asarray(atoms.positions)
        d = {}
        for a in range(len(z)):
            for b in range(a + 1, len(z)):
                d.setdefault(tuple(sorted((z[a], z[b]))), []).append(float(np.linalg.norm(pos[a] - pos[b])))
        return ("0D", formula, {k: sorted(v) for k, v in d.items()})
    ds = spglib.get_symmetry_dataset((atoms.cell.array, atoms.get_scaled_positions(), z), symprec=1e-3)
    get = (lambda k: ds[k]) if isinstance(ds, dict) else (lambda k: getattr(ds, k))
    cell = atoms.cell.array
    per = [cell[i] for i in range(3) if atoms.pbc[i]]
    size = abs(np.linalg.det(cell)) if len(per) == 3 else (np.linalg.norm(np.cross(*per)) if len(per) == 2
                                                           else np.linalg.norm(per[0]))
    return ("P", formula, int(get("number")), tuple(sorted(zip(z, get("wyckoffs")))), float(size) / len(z))


def _repeats(a, b):
    if a[0] != b[0] or a[1] != b[1]:
        return False
    if a[0] == "0D":
        return set(a[2]) == set(b[2]) and all(len(a[2][k]) == len(b[2][k]) and
                                              all(abs(x - y) <= 1e-3 for x, y in zip(a[2][k], b[2][k])) for k in a[2])
    return a[2:4] == b[2:4] and abs(a[4] - b[4]) <= 0.01 * max(a[4], b[4])


def _expected(job, p):
    import ase.io
    lines = [json.loads(x) for x in (job / "index.jsonl").read_text().splitlines()]
    keys = []
    for line in lines:
        atoms = ase.io.read(str(job / line["file"]))
        if p == 3:
            atoms.pbc = True
        keys.append(_key(atoms, p > 0))
    out = []
    kept = []
    for i, k in enumerate(keys):
        dup = next((j for j in kept if _repeats(k, keys[j])), None)
        out.append(dup)
        if dup is None:
            kept.append(i)
    return out


# --- (A) 2: screen.dedupe ---------------------------------------------------------------------------------

@pytest.mark.parametrize("p", PERIODS)
def test_dedupe_spglib(tmp_path, p):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    job = _job(tmp_path, p)
    reg = _reg()
    built = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    assert built.structure is None
    lines = _index(built.report)
    expected = _expected(job, p)
    assert [x["duplicate_of"] for x in lines] == expected
    assert expected[1] == 0 and expected.count(None) == len(expected) - 1      # the rotated copy, and only it
    assert {x["screen_deduped_as"] for x in lines} == {"spglib"}
    assert [x["survived"] for x in lines] == [d is None for d in expected]
    run = Path(built.report["run"])
    assert run.parent == job and run.name.startswith("screen-") and len(run.name) == len("screen-") + 8
    assert json.loads((run / "screen.json").read_text())["kind"] == "screen.dedupe"


def test_dedupe_refusals(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import screen as S
    from mace.core.refusal import RefusedError
    reg = _reg()
    other = tmp_path / "x.json"
    other.write_text("{}")
    with pytest.raises(RefusedError) as e:
        reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(other)})
    assert e.value.refusals[0].reason == S.NOT_A_JOB.format(path=other)
    job = _job(tmp_path, 3)
    data = json.loads((job / "job.json").read_text())
    data["status"] = "running"
    (job / "job.json").write_text(json.dumps(data))
    with pytest.raises(RefusedError) as e:
        reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    assert e.value.refusals[0].reason == S.JOB_RUNNING.format(path=job)


# --- (A) 3: screen.dedupe_matcher ---------------------------------------------------------------------------

@pytest.mark.parametrize("p", (3, 2))
def test_dedupe_matcher_equals_structure_matcher(tmp_path, p):
    pytest.importorskip("ase")
    pytest.importorskip("pymatgen.analysis.structure_matcher")
    import ase.io
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor
    job = _job(tmp_path, p)
    reg = _reg()
    built = reg.run(reg.get("screen.dedupe_matcher"), values={"matcher.job": _file(job / "job.json")})
    lines = _index(built.report)
    sm = StructureMatcher()
    structs = []
    for x in lines:
        a = ase.io.read(str(job / x["file"]))
        a.pbc = True
        structs.append(AseAtomsAdaptor.get_structure(a))
    kept, want = [], []
    for i, s in enumerate(structs):
        dup = next((j for j in kept if sm.fit(s, structs[j])), None)
        want.append(dup)
        if dup is None:
            kept.append(i)
    assert [x["duplicate_of"] for x in lines] == want
    assert {x["screen_deduped_as"] for x in lines} == {"pymatgen StructureMatcher"}


# --- the stub models (preopt's registry and tier hooks) ----------------------------------------------------------

def _stub_calc():
    from ase.calculators.lj import LennardJones

    class Stub(LennardJones):
        """LJ for every element; helium is outside what it was trained on."""

        def calculate(self, atoms=None, properties=("energy",), system_changes=None):
            if atoms is not None and 2 in [int(z) for z in atoms.numbers]:
                raise RuntimeError("stub: no parameters for He")
            if system_changes is None:
                from ase.calculators.calculator import all_changes
                system_changes = all_changes
            super().calculate(atoms, properties, system_changes)
    return Stub(sigma=1.3, epsilon=0.05, rc=5.0)


STUB = {"id": "stub-lj", "label": "Stub LJ (tests)", "backend": "mace_mp", "default": True,
        "code": {"package": "stub", "license": "MIT", "pin": "stub==0"}, "weights": {"license": "MIT"},
        "training_data": ["StubSet (made up for the tests)"], "citation": [{"text": "none"}]}
ACAD = {"id": "stub-acad", "label": "Stub Acad (tests)", "backend": "mace_mp", "academic": True,
        "code": {"package": "stub", "license": "MIT", "pin": "stub==0"}, "weights": {"license": "ASL", "url": "x"},
        "training_data": ["StubSet (made up for the tests)"], "citation": [{"text": "none"}]}
NEEDS_ACK = {"status": "needs_ack", "reason": "academic, non-commercial use needs your acknowledgment",
             "hint": "mace mlip fetch stub-acad --accept-academic-license"}


def _install_stubs(set_attr):
    """The stub models through preopt's registry and tier hooks (``set_attr(obj, name, value)``: monkeypatch's in
    the tests, plain ``setattr`` in a child process); the list of ``(method, device)`` each tier was asked for."""
    from mace.methods import mlip as methods_mlip
    from mace.preopt import core, detect, registry
    models = [STUB, ACAD]
    set_attr(registry, "load", lambda path=None, scope="preopt", include_academic=False:
             [m for m in models if include_academic or not m.get("academic")])
    set_attr(detect, "mlip_status", lambda m, **kw: dict(NEEDS_ACK) if m.get("academic") and
             detect.academic_ack(m) is None else {"status": "ready", "reason": "", "hint": ""})
    calls = []

    def resolve(method, **kw):
        calls.append((method, kw.get("device")))
        model = registry.get(method.split(":", 1)[1])
        return core.Tier(method, "mlip", f"ML potential: {registry.tag(model)}", True, "",
                         lambda atoms, **_: _stub_calc(), registry.provenance_info(model))
    set_attr(core, "resolve_tier", resolve)
    methods_mlip.descriptors.cache_clear()
    return calls


@pytest.fixture
def stub(monkeypatch, tmp_path):
    from mace.methods import mlip as methods_mlip
    from mace.preopt import core
    for k in ("MACE_GUI_GPU", "SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("MACE_MLIP_DIR", str(tmp_path / "mlip"))
    calls = _install_stubs(monkeypatch.setattr)
    real = core.preoptimize
    seen = []

    def spy(atoms, method="springs", **kw):
        seen.append((method, kw.get("fallback")))
        return real(atoms, method, **kw)
    monkeypatch.setattr(core, "preoptimize", spy)
    yield {"calls": calls, "seen": seen}
    methods_mlip.descriptors.cache_clear()


def _ack(tmp_path, mid="stub-acad", when="2026-01-01T00:00:00Z"):
    d = tmp_path / "mlip" / mid
    d.mkdir(parents=True, exist_ok=True)
    (d / "ACADEMIC.json").write_text(json.dumps({"id": mid, "acknowledged_utc": when}))


def _mlip(reg, inp, **values):
    return reg.run(reg.get("screen.mlip"), values={"screen.job": _file(inp), **values})


# --- (A) 4: screen.mlip ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("p", PERIODS)
def test_mlip_stub_model(tmp_path, stub, p):
    pytest.importorskip("ase")
    import ase.io
    job = _job(tmp_path, p)
    reg = _reg()
    built = _mlip(reg, job / "job.json")
    lines = _index(built.report)
    assert {m for m, _ in stub["seen"]} == {"mlip:stub-lj"} and {f for _, f in stub["seen"]} == {False}
    assert {m for m, _ in stub["calls"]} == {"mlip:stub-lj"}                      # one method per run
    for x in lines:
        if p == 0 and x["formula"] == "He":
            assert x["status"] == "failed" and not x["survived"] and "He" in x["reason"]
            continue
        assert x["status"] == "screened" and x["survived"]
        relaxed = ase.io.read(str(job / x["relaxed"]))
        if p == 3:
            relaxed.pbc = True
        relaxed.calc = _stub_calc()
        e = relaxed.get_potential_energy() / len(relaxed)
        assert abs(x["mlip_energy_per_atom"] - e) < 1e-4
    ok = [x for x in lines if x["survived"]]
    assert sorted(x["mlip_rank"] for x in ok) == list(range(1, len(ok) + 1))
    by_rank = sorted(ok, key=lambda x: x["mlip_rank"])
    assert [x["mlip_energy_per_atom"] for x in by_rank] == sorted(x["mlip_energy_per_atom"] for x in ok)
    method = built.report["method"]
    assert method["model"] == "stub-lj" and method["label"].startswith("Stub LJ (tests)")
    assert method["reference"] == "StubSet (made up for the tests)" and method["tier"] == 1
    assert method["device"] == "cuda:0"
    rec = built.info["record"]
    assert ("gpu_device", "cuda:0") in rec.provenance
    assert json.loads(rec.recipe)["params"]["screen.model"] == "stub-lj"     # the default, resolved and recorded


def test_mlip_single_point(tmp_path, stub):
    pytest.importorskip("ase")
    import ase.io
    job = _job(tmp_path, 3)
    reg = _reg()
    built = _mlip(reg, job / "job.json", **{"screen.step": "SP"})
    for x in _index(built.report):
        atoms = ase.io.read(str(job / x["file"]))
        atoms.pbc = True
        atoms.calc = _stub_calc()
        assert abs(x["mlip_energy_per_atom"] - atoms.get_potential_energy() / len(atoms)) < 1e-9
        # F3-50: a single point does not move the cell, so it stores no volume change (as an OPT of a molecule)
        assert x["mlip_volume_change"] is None and x["relaxed"] is None
    assert stub["seen"] == []                                                # no preoptimize for a single point


def test_mlip_reads_a_dedupe_index(tmp_path, stub):
    pytest.importorskip("ase")
    job = _job(tmp_path, 3)
    reg = _reg()
    dd = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    built = _mlip(reg, dd.report["index"])
    lines = _index(built.report)
    assert [x["i"] for x in lines] == [x["i"] for x in _index(dd.report) if x["survived"]]
    assert {x["screen_deduped_as"] for x in lines} == {"spglib"}


# --- (A) 5: the device (BK73, decision 48) ----------------------------------------------------------------------

def test_device(tmp_path, stub, monkeypatch):
    pytest.importorskip("ase")
    from mace.gui import resources
    job = _job(tmp_path, 1)
    reg = _reg()

    def device():
        b = _mlip(reg, job / "job.json")
        return b.report["method"]["device"], dict(b.info["record"].provenance)["gpu_device"]
    assert resources.gpu_device() == "0"
    assert device() == ("cuda:0", "cuda:0")                                   # no setting: device 0
    monkeypatch.setenv("MACE_GUI_GPU", "1")
    assert device() == ("cuda:1", "cuda:1")
    monkeypatch.delenv("MACE_GUI_GPU")
    cfg = tmp_path / "cfg" / "mace"
    cfg.mkdir(parents=True)
    (cfg / "gui.json").write_text(json.dumps({"version": 2, "settings": {"gpu_device": "1"}}))
    assert device() == ("cuda:1", "cuda:1")                                   # the stored GUI setting, no env
    monkeypatch.setenv("MACE_GUI_GPU", "none")
    assert device() == ("cpu", "cpu")
    assert [d for _, d in stub["calls"]] == ["cuda:0", "cuda:1", "cuda:1", "cpu"]


# --- (A) 6: academic models (BK70, X1b-02, X1b-03, X1b-13) -------------------------------------------------------

def test_academic_model(tmp_path, stub):
    pytest.importorskip("ase")
    from mace.builder import licenses
    from mace.core.refusal import RefusedError
    got = {c.value: c for c in licenses.model_choices({}, None)}
    assert got["stub-lj"].offered and not got["stub-acad"].offered
    assert got["stub-acad"].reason == f"{NEEDS_ACK['reason']} ({NEEDS_ACK['hint']})"
    job = _job(tmp_path, 3)
    reg = _reg()
    with pytest.raises(RefusedError) as e:
        _mlip(reg, job / "job.json", **{"screen.model": "stub-acad"})
    assert any(r.reason.startswith(NEEDS_ACK["reason"]) and NEEDS_ACK["hint"] in r.reason
               for r in e.value.refusals)
    _ack(tmp_path)
    built = _mlip(reg, job / "job.json", **{"screen.model": "stub-acad"})     # validates without any flag
    prov = built.info["record"].provenance
    assert ("license_tag", "(academic license)") in prov
    assert ("acknowledged", "stub-acad 2026-01-01T00:00:00Z") in prov
    assert built.report["method"]["label"].startswith("Stub Acad (tests) (academic license)")
    db = tmp_path / "materials.db"
    from mace.database.materials import MaterialDatabase
    mdb = MaterialDatabase(str(db), ase_db_path=str(tmp_path / "structures.db"))
    out = reg.resolve(reg.get("screen.mlip").on_finish)({"report": built.report}, built.info["record"], db=str(db),
                                                        lock=None)
    assert out["saved"]
    rec = mdb.get_build_record(out["saved"][0]["material_id"])
    assert ("license_tag", "(academic license)") in rec.provenance
    assert ("acknowledged", "stub-acad 2026-01-01T00:00:00Z") in rec.provenance
    # F3-31: the calculations row carries the tag and the acknowledgment too (what the explorer and the CLI read)
    import sqlite3
    with sqlite3.connect(str(db)) as con:
        rows = [json.loads(r[0]) for r in con.execute("SELECT settings_json FROM calculations")]
    assert rows and len(rows) == len(out["saved"])
    for s in rows:
        assert (s["license_tag"], s["acknowledged"]) == ("(academic license)", "stub-acad 2026-01-01T00:00:00Z")


# --- on_finish (option R) ----------------------------------------------------------------------------------------

def test_on_finish_rows(tmp_path, stub):
    pytest.importorskip("ase")
    import sqlite3
    from mace.builder import screen as S
    from mace.database.materials import MaterialDatabase
    job = _job(tmp_path, 3)
    reg = _reg()
    dd = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    built = _mlip(reg, dd.report["index"])
    db = tmp_path / "materials.db"
    MaterialDatabase(str(db), ase_db_path=str(tmp_path / "structures.db"))
    out = S.on_finish({"report": built.report}, built.info["record"], db=str(db), lock=None)
    lines = [x for x in _index(built.report) if x["status"] == "screened"]
    assert [s["token"] for s in out["saved"]] == [x["token"] for x in lines]
    assert [s["material_id"] for s in out["saved"]] == [x["token"] for x in lines]      # BK41's tokens
    con = sqlite3.connect(str(db))
    rows = con.execute("SELECT calc_id, material_id, calc_type, status, code, work_dir, output_file, settings_json, "
                       "method_fingerprint FROM calculations ORDER BY calc_id").fetchall()
    assert len(rows) == len(lines)
    for calc_id, mid, ct, status, code, wd, of, sj, fp in rows:
        assert (ct, status, code, wd, of) == ("OPT", "completed", "mlip", built.report["run"], built.report["index"])
        assert fp == built.report["method"]["fingerprint"]
        assert set(json.loads(sj)) == {"screen_run", "rank", "tier", "reference", "screen_token"}
        names = {r[0] for r in con.execute("SELECT property_name FROM properties WHERE calc_id = ?", (calc_id,))}
        assert names == set(S.SCREEN_KEYS)
    assert con.execute("SELECT COUNT(*) FROM materials").fetchone()[0] == len(lines)
    con.close()
    assert S.on_finish({"report": built.report}, built.info["record"], db=None, lock=None)["saved"] == []


# --- (A) 7: option R into a materials.db built from the example suite; WriterBusy through the GUI route ------------

CLI = REPO_ROOT / "mace_cli"


def _env(root, **extra):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DOS_TEMPERATURE_K")}
    e.update(MACE_SITE_CONFIG=str(root / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    # the user's cache, settings and data folders stay out of reach: XDG folders beside root, in the test's temp
    # (F456-166: `mace cluster estimate --history` wrote its index into ~/.cache/mace); QE's pseudopotential root is
    # the session's temp one (tests/conftest.py)
    xdg = root.parent / f"{root.name}.xdg"
    e.update({f"XDG_{k}_HOME": str(xdg / k.lower()) for k in ("CACHE", "CONFIG", "DATA", "STATE")})
    e.setdefault("MACE_QE_PSEUDO_ROOT", str(xdg / "pseudo"))
    e.update(extra)
    return e


def _cli(root, *args, **extra):
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(root), env=_env(root, **extra),
                          capture_output=True, text=True, timeout=900)


@pytest.fixture(scope="module")
def suite_db(tmp_path_factory):
    """The example suite built into a materials.db through mace_cli, as Update from Folder builds it."""
    pytest.importorskip("ase")
    root = tmp_path_factory.mktemp("screen_suite")
    for args in (("examples", "copy", "suite"),
                 ("analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
                  "--skip-unchanged")):
        p = _cli(root, *args)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return root / "suite" / "materials.db"


def _rows(db, sql, args=()):
    import sqlite3
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(sql, args).fetchall()


def test_on_finish_into_the_suite_database(tmp_path, stub, suite_db):
    import shutil
    from mace.builder import screen as S
    from mace.gui import builder_routes, dbwriters
    db = tmp_path / "materials.db"
    shutil.copyfile(suite_db, db)
    before = _rows(db, "SELECT calc_id, material_id, calc_type, status, code FROM calculations ORDER BY calc_id")
    props = _rows(db, "SELECT COUNT(*) FROM properties")[0][0]
    job = _job(tmp_path, 3)
    reg = _reg()
    dd = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    built = _mlip(reg, dd.report["index"])
    kind = reg.get("screen.mlip")
    token = dbwriters.acquire(db, "Database build")                  # another writer holds it: 409, nothing written
    try:
        with pytest.raises(dbwriters.WriterBusy):
            builder_routes._on_finish(kind, {"report": built.report}, built.info["record"], db)
    finally:
        dbwriters.release(db, token)
    assert _rows(db, "SELECT COUNT(*) FROM calculations")[0][0] == len(before)
    out = builder_routes._on_finish(kind, {"report": built.report}, built.info["record"], db)
    lines = [x for x in _index(built.report) if x["status"] == "screened"]
    assert len(out["saved"]) == len(lines) == 3
    after = _rows(db, "SELECT calc_id, material_id, calc_type, status, code FROM calculations ORDER BY calc_id")
    assert [r for r in after if r[4] != "mlip"] == before                    # the suite's runs are untouched
    new = [r for r in after if r[4] == "mlip"]
    assert sorted(r[1] for r in new) == sorted(x["token"] for x in lines)
    assert {(r[2], r[3]) for r in new} == {("OPT", "completed")}
    got = _rows(db, "SELECT property_name, calc_id FROM properties WHERE calc_id IN (%s)" % ",".join("?" * len(new)),
                [r[0] for r in new])
    assert sorted(n for n, _ in got) == sorted(list(S.SCREEN_KEYS) * len(new))
    assert _rows(db, "SELECT COUNT(*) FROM properties")[0][0] == props + len(got)
    units = dict(_rows(db, "SELECT property_name, property_unit FROM properties WHERE calc_id = ?", (new[0][0],)))
    from mace.utils import property_keys
    assert all(units[n] == (property_keys.key(n).unit if property_keys.key(n) else None) for n in S.SCREEN_KEYS)


# --- (A) 7b: the CLI and MCP routes write the rows; --academic lists only ------------------------------------------

_CHILD = """
import runpy, sys
sys.path[:0] = [{tests!r}, {repo!r}]
import test_bld_screen as T
T._install_stubs(setattr)
sys.argv = [{cli!r}, "--no-banner"] + {args!r}
runpy.run_path({cli!r}, run_name="__main__")
"""


def _stubbed_cli(tmp_path, *args):
    code = _CHILD.format(tests=str(REPO_ROOT / "tests"), repo=str(REPO_ROOT), cli=str(CLI), args=list(args))
    env = _env(tmp_path, XDG_CONFIG_HOME=str(tmp_path / "cfg"), MACE_MLIP_DIR=str(tmp_path / "mlip"),
               MACE_GUI_GPU="none")
    return subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), capture_output=True, text=True, timeout=600,
                          env=env)


def test_cli_route_writes_the_rows(tmp_path, stub):
    job = _job(tmp_path, 3)
    db = tmp_path / "screen.db"
    p = _stubbed_cli(tmp_path, "build", "run", "screen.mlip", "--screen-job", str(job / "job.json"), "--db", str(db),
                     "--no-input")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    n = len(_sets()[3])
    assert f"Saved {n} results to {db} as runs" in p.stdout
    assert _rows(db, "SELECT COUNT(*), MIN(code), MAX(code) FROM calculations")[0] == (n, "mlip", "mlip")


def test_cli_academic_flag_lists_only(tmp_path, stub):
    plain = _stubbed_cli(tmp_path, "build", "run", "screen.mlip", "--help")
    asked = _stubbed_cli(tmp_path, "build", "run", "screen.mlip", "--help", "--academic")
    assert plain.returncode == asked.returncode == 0, plain.stderr + asked.stderr
    flat = lambda t: " ".join(t.split())                                       # noqa: E731 (argparse wraps)
    assert "stub-lj" in flat(plain.stdout) and "stub-acad" not in flat(plain.stdout)
    assert "stub-acad (not available)" in flat(asked.stdout)
    assert "--academic" in plain.stdout


def _mcp(tmp_path, name):
    from mace.builder import mcp
    from mace.mcp_server import plugins  # noqa: F401
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.registry import Registry, load_plugins
    from mace.mcp_server.server import Dispatcher
    d = Dispatcher(ServerConfig(root=tmp_path))
    reg = Registry()
    load_plugins(reg, [s for s in mcp.plugin_specs() if s.name == name])
    d.registry = reg
    return d


def test_mcp_route_writes_the_rows(tmp_path, stub):
    from mace.builder import mcp
    job = _job(tmp_path, 3)
    spec = next(s for s in mcp.plugin_specs() if s.name == "builder_run")
    assert spec.schema["properties"]["db"]["type"] == "string" and "db" in mcp.builder_describe("screen.mlip")["takes"]
    out = _mcp(tmp_path, "builder_run").call_tool(
        "builder_run", {"kind": "screen.mlip", "settings": {"screen_job": {"path": "job3/job.json"}}, "db": "screen.db"})
    assert not out["isError"], out
    n = len(_sets()[3])
    assert len(out["structuredContent"]["on_finish"]["saved"]) == n
    assert _rows(tmp_path / "screen.db", "SELECT COUNT(*), MIN(code) FROM calculations")[0] == (n, "mlip")


def test_mcp_listing_academic_flag(tmp_path, stub):
    from mace.builder import mcp

    def models(man):
        k = next(k for k in man["kinds"] if k["id"] == "screen.mlip")
        return {c["value"] for f in k["form"]["fields"] if f.get("key") == "screen.model" for c in f["choices"]}
    assert models(mcp.builder_list(full=True)) == {"stub-lj"}
    assert models(mcp.builder_list(academic=True, full=True)) == {"stub-lj", "stub-acad"}


# --- (A) 8: DB <-> GUI parity ----------------------------------------------------------------------------------------

def _screen_calc(tmp_path, stub_):
    from mace.builder import screen as S
    from mace.database.materials import MaterialDatabase
    job = _job(tmp_path, 3)
    reg = _reg()
    dd = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    built = _mlip(reg, dd.report["index"])
    db = tmp_path / "materials.db"
    MaterialDatabase(str(db), ase_db_path=str(tmp_path / "structures.db"))
    out = S.on_finish({"report": built.report}, built.info["record"], db=str(db), lock=None)
    return db, out["saved"][0]["calc_id"]


def test_properties_rows_of_a_screen_calculation(tmp_path, stub):
    import sqlite3
    from mace.builder import screen as S
    from mace.gui import properties_routes as PR
    from mace.properties import rows as prop_rows
    db, cid = _screen_calc(tmp_path, stub)
    with sqlite3.connect(str(db)) as conn:
        calc = prop_rows.calc_dict(conn, cid)
        rows, _, _ = PR._rows_of(conn, calc)
        stored = conn.execute("SELECT property_name FROM properties WHERE calc_id = ?", (cid,)).fetchall()
    assert sorted(r["name"] for r in rows) == sorted(n for n, in stored) == sorted(S.SCREEN_KEYS)
    assert {r["calc_id"] for r in rows} == {cid}


#: BK57 (PG-DB's table): the units the screening keys are stored and shown with; the volume change is a percentage
SCREEN_UNITS = {"mlip_energy_per_atom": "eV/atom", "mlip_volume_change": "%", "mlip_max_force": "eV/Å"}
SCREEN_CATEGORIES = {"mlip_energy_per_atom": "energy", "mlip_rank": "computational",
                     "mlip_volume_change": "structural", "mlip_max_force": "optimization",
                     "screen_deduped_as": "computational"}


def test_screen_keys_units_and_labels(tmp_path, stub):
    import sqlite3
    from mace.builder import screen as S
    from mace.gui import properties_routes as PR
    from mace.properties import display, rows as prop_rows
    from mace.utils import property_keys
    assert all(property_keys.known(n) for n in S.SCREEN_KEYS)
    assert {n: property_keys.category(n) for n in S.SCREEN_KEYS} == SCREEN_CATEGORIES
    db, cid = _screen_calc(tmp_path, stub)
    with sqlite3.connect(str(db)) as conn:
        rows, _, _ = PR._rows_of(conn, prop_rows.calc_dict(conn, cid))
        stored = dict(conn.execute("SELECT property_name, property_unit FROM properties WHERE calc_id = ?", (cid,)))
    by = {r["name"]: r for r in rows}
    for name, unit in SCREEN_UNITS.items():
        assert stored[name] == unit and by[name]["unit"] == unit
    for name in S.SCREEN_KEYS:
        assert by[name]["label"] != display.label_of_name(name)            # a label of its own (DB-15)


def test_properties_route_by_calculation_id(tmp_path, stub):
    from mace.builder import screen as S
    from mace.gui import properties_routes as PR
    from test_properties_edges import St
    db, cid = _screen_calc(tmp_path, stub)
    view = PR.run_view(St(tmp_path), None, hint=db.name, calc_id=cid)
    assert view["state"] == "db" and view["calc"]["calc_id"] == cid
    assert sorted(r["name"] for r in view["rows"]) == sorted(S.SCREEN_KEYS)


# --- (A) 9: a screen row is not a CRYSTAL run to the readers that mean one ------------------------------------------

def _dft_and_screen(tmp_path, *, dft=True):
    """A materials.db with one material: a completed CRYSTAL SP (its energy stored; unless ``dft`` is False), then a
    newer machine-learned pre-screen run (``code`` "mlip", OPT, completed, its index as the output)."""
    from mace.database.materials import MaterialDatabase
    db = tmp_path / "materials.db"
    mdb = MaterialDatabase(str(db), ase_db_path=str(tmp_path / "structures.db"))
    mdb.create_material("mat1", "C", 227, dimensionality="CRYSTAL", source_type="test")
    out = tmp_path / "mat1_sp.out"
    out.write_text("x\n")
    dft_id = None
    if dft:
        dft_id = mdb.create_calculation("mat1", "SP", work_dir=str(tmp_path))
        mdb.update_calculation_status(dft_id, "completed", output_file=str(out))
        mdb.store_material_property("mat1", "total_energy_au", -75.0, "energy", calc_id=dft_id, property_unit="Ha")
    run = tmp_path / "screen-x"
    run.mkdir()
    (run / "index.jsonl").write_text("")
    sid = mdb.create_calculation("mat1", "OPT", work_dir=str(run), settings={"screen_run": run.name})
    mdb.store_run_columns(sid, code="mlip")
    mdb.update_calculation_status(sid, "completed", output_file=str(run / "index.jsonl"))
    return mdb, db, dft_id, sid, out


def test_batch_children_leave_out_a_screen_row(tmp_path):
    import os as _os
    from mace.gui import batch
    _dft_and_screen(tmp_path)
    assert batch.db_children(tmp_path)[_os.path.realpath(tmp_path / "mat1_sp.out")] == []


def test_status_report_counts_leave_out_a_screen_row(tmp_path, capsys):
    from mace.database.utils import database_status_report as R
    _, db, _, _, _ = _dft_and_screen(tmp_path)
    capsys.readouterr()
    R.analyze_database(str(db))
    text = capsys.readouterr().out
    assert "Total calculations: 1" in text and "OPT" not in text.split("Calculation Type Breakdown")[1].split("\n\n")[0]


def test_workflow_next_step_leaves_out_a_screen_row(tmp_path):
    mdb, _, _, _, _ = _dft_and_screen(tmp_path, dft=False)
    assert mdb.get_next_calculation_in_workflow("mat1") == "OPT"


def test_reference_energies_leave_out_a_screen_row(tmp_path):
    import sqlite3
    from mace.properties import reference
    _, db, dft_id, _, _ = _dft_and_screen(tmp_path)
    with sqlite3.connect(str(db)) as conn:
        parts = reference.candidates(conn, limit=1, material_id="mat1")
    assert [p.calc_id for p in parts] == [dft_id]


def test_auto_submit_leaves_out_a_screen_row(tmp_path):
    from types import SimpleNamespace
    from mace.database.materials import create_material_id_from_file
    from mace.queue.manager import EnhancedCrystalQueueManager
    mdb, _, _, _, _ = _dft_and_screen(tmp_path, dft=False)
    d12 = tmp_path / "decks" / "mat1.d12"
    d12.parent.mkdir()
    d12.write_text("x\n")
    assert create_material_id_from_file(str(d12)) == "mat1"
    sent = []
    me = SimpleNamespace(d12_dir=d12.parent, max_submit_per_callback=5, enable_tracking=True, db=mdb, max_jobs=10,
                         reserve_slots=0, _queued_job_count=lambda: 0,
                         submit_calculation=lambda f: sent.append(Path(f).name) or "c1")
    EnhancedCrystalQueueManager.process_new_d12_files(me)
    assert sent == ["mat1.d12"]


# --- rank (BK68, R-scr-4) -----------------------------------------------------------------------------------------

def test_rank(tmp_path, stub):
    pytest.importorskip("ase")
    from mace.builder import screen as S
    from mace.core.refusal import RefusedError
    job = _job(tmp_path, 3)
    reg = _reg()
    built = _mlip(reg, job / "job.json")
    r = reg.run(reg.get("screen.rank"), values={"rank.screen": _file(built.report["index"]), "rank.top_k": 2})
    lines = _index(r.report)
    kept = sorted((x for x in lines if x["survived"]), key=lambda x: x["mlip_rank"])
    assert len(kept) == 2
    energies = sorted(x["mlip_energy_per_atom"] for x in _index(built.report) if x["survived"])
    assert [x["mlip_energy_per_atom"] for x in kept] == energies[:2]
    dd = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    with pytest.raises(RefusedError) as e:
        reg.run(reg.get("screen.rank"), values={"rank.screen": _file(dd.report["index"])})
    assert e.value.refusals[0].reason == S.NO_ENERGIES.format(path=dd.report["index"])
    mixed = [dict(x) for x in _index(built.report)]
    mixed[0]["method_fingerprint"] = "another"
    Path(built.report["index"]).write_text("".join(json.dumps(x) + "\n" for x in mixed))
    with pytest.raises(RefusedError) as e:
        reg.run(reg.get("screen.rank"), values={"rank.screen": _file(built.report["index"])})
    assert e.value.refusals[0].reason == S.MIXED_METHODS
    none = [dict(x, survived=False) for x in mixed]
    Path(built.report["index"]).write_text("".join(json.dumps(x) + "\n" for x in none))
    with pytest.raises(RefusedError) as e:
        reg.run(reg.get("screen.rank"), values={"rank.screen": _file(built.report["index"])})
    assert e.value.refusals[0].reason == S.NOTHING_TO_RANK


# --- (A) 10: BK59/BK61, a screen run twice gives equal indexes -------------------------------------------------

@pytest.mark.parametrize("p", (3, 0))
def test_screen_twice_equal_index(tmp_path, stub, p):
    pytest.importorskip("ase")
    job = _job(tmp_path, p)
    reg = _reg()
    dd = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    first_dd = Path(dd.report["index"]).read_bytes()
    a = _mlip(reg, job / "job.json")
    first = Path(a.report["index"]).read_bytes()
    dd2 = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    b = _mlip(reg, job / "job.json")
    assert (dd2.report["index"], b.report["index"]) == (dd.report["index"], a.report["index"])
    assert Path(dd2.report["index"]).read_bytes() == first_dd
    assert Path(b.report["index"]).read_bytes() == first


# --- (B) live: the default model, opt-in (MACE_BUILDER_LIVE_MLIP=1; MACE's MLIP environment set up) -------------

@pytest.mark.skipif(os.environ.get("MACE_BUILDER_LIVE_MLIP") != "1", reason="the live MLIP case is opt-in "
                    "(MACE_BUILDER_LIVE_MLIP=1 with MACE's MLIP environment set up)")
@pytest.mark.parametrize("p", (3, 0))
def test_mlip_live_default_model(tmp_path, p):
    pytest.importorskip("ase")
    import time
    from mace.builder import deps
    from mace.preopt import detect, registry
    mid = registry.default_id("preopt")
    if detect.mlip_status(registry.get(mid))["status"] != "ready":
        pytest.skip(f"{mid} is not ready here")
    job = _job(tmp_path, p)
    reg = _reg()
    t0 = time.monotonic()
    built = _mlip(reg, job / "job.json")
    seconds = time.monotonic() - t0
    lines = _index(built.report)
    dev = deps.gpu_device()
    print(f"live {p}D: {mid}, device {built.report['method']['device']}, {len(lines)} candidates in {seconds:.1f} s; "
          + "; ".join(f"{x['token']} {x['status']} {x.get('mlip_energy_per_atom')}" for x in lines))
    assert built.report["method"]["model"] == mid and not registry.is_academic(registry.get(mid))
    assert built.report["method"]["device"] == ("cpu" if dev == "none" else f"cuda:{dev}")
    ok = [x for x in lines if x["survived"]]
    assert ok and all(math.isfinite(x["mlip_energy_per_atom"]) for x in ok)
    assert sorted(x["mlip_rank"] for x in ok) == list(range(1, len(ok) + 1))
