"""The handoff helpers and the handoff check (CORE §12, CODES §13).

``structure_for_child`` (I6, H1, H2) and ``map_intent`` (CORE §8 ME3-ME5, §4 K4) in
``mace/core/handoff.py``; the empty ladder data, ``parent_structure`` and ``check_handoff`` (order 1-6
with step 6b) in ``mace/codes/handoff.py``; CRYSTAL's ``accepts_handoff``.

The stand-in codes live in a stub module registered by the ``standins`` fixture. They read their own
JSON outputs and inputs (``{"p8_output": <code>, ...}``). CRYSTAL parents are copies, in ``tmp_path``,
of repository outputs (never the ``test/`` corpus).
"""
import dataclasses
import itertools
import json
import re
import shutil
import string
import subprocess
import sys
import types
from pathlib import Path

import pytest

from helpers import minimal_env
from mace import codes
from mace.codes import base
from mace.codes import handoff as codes_handoff
from mace.core import handoff as core_handoff
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.dynamics import MDIntent
from mace.core.handoff import KMESH_NOT_CARRIED, Ask, IntentMapping, map_intent, structure_for_child
from mace.core.intent import Intent
from mace.core.kmesh import KMesh, map_kmesh
from mace.core.methods import LadderData, MethodDescriptor, banner_lines
from mace.core.refusal import Refusal, RefusedError
from mace.core.run import RunHandle
from mace.core.selection import OfferContext
from mace.core.structure import Structure
from mace.core.trajectory import FrameRule, FrameSummary, TrajectoryRef, select_frames
from mace.methods import descriptor, descriptors
from test_option_schema_generators import _ClassicalMixin, _ElectronicMixin, _FakeBase, _Policy

REPO_ROOT = Path(__file__).resolve().parent.parent
EXISTING = REPO_ROOT / "tests" / "data" / "existing_calcs"
LOW_DIM = REPO_ROOT / "tests" / "data" / "low_dim_groups"
EXAMPLES = REPO_ROOT / "examples" / "gui" / "outputs"
STUB = "_mace_test_handoff_fakes"

A = 1.7834
DIAMOND = Structure.from_cell((6, 6), ((0.0, 0.0, 0.0), (0.8917, 0.8917, 0.8917)),
                              ((0.0, A, A), (A, 0.0, A), (A, A, 0.0)), pbc=(True, True, True))
VELOCITIES = ((0.1, 0.0, 0.0), (-0.1, 0.0, 0.0))


# --- the stand-in codes ---------------------------------------------------------------------------

class _Standin(_FakeBase):
    """A code that reads its own JSON files; ``RECORD`` holds its capability record."""
    RECORD = {}

    def __init__(self):
        self.name, self.label = self.NAME, self.LABEL
        self.capabilities = base.CodeCapabilities(**self.RECORD)
        self.model = _Policy(self.capabilities.model_kind)

    @staticmethod
    def _doc(path):
        return json.loads(Path(path).read_text())

    def claims_output(self, path, head):
        return head.startswith(('{"p8_output": "%s"' % self.NAME).encode())

    def claims_input(self, path, text):
        return text.startswith('{"p8_input": "%s"' % self.NAME)

    def classify(self, out):
        status = self._doc(out)["status"]
        return status, (None if status == "completed" else "scf")

    def final_structure(self, out):
        s = self._doc(out).get("structure")
        return None if s is None else Structure.from_dict(s)

    def accepts_handoff(self, calc, parent, parent_code):
        if calc.settings.get("p8_refuse_handoff"):
            return [Refusal("%s needs files of its own %s run" % (self.LABEL, self.LABEL), axis="source",
                            value=parent_code, code=self.NAME, category="handoff")]
        return []


_DFT = dict(domain=frozenset({"electronic"}), facets=frozenset({"electronic"}), drive="batch", model_kind="fakepw",
            periodicities={d: ("supported", "") for d in range(4)},
            calc_kinds={k: ("supported", "") for k in ("SP", "OPT", "FREQ", "BAND")},
            method_classes={"dft": ("supported", "")}, models={"dft": base.ModelSupport(("B3LYP", "PBE"), "native")},
            functionals={"B3LYP": (True, ""), "PBE": (True, "")}, dispersion=frozenset({"D3BJ", "D3ZERO"}),
            spin_modes=frozenset({"closed", "collinear"}))
LIMIT = "FAKEQEL does not run the D3BJ dispersion with B3LYP"


class _QE(_ElectronicMixin, _Standin):
    """QE-like (QE.md Q18): closed and collinear spin, D3BJ and D3ZERO, B3LYP and PBE."""
    NAME, LABEL, RECORD = "_p8qe", "FAKEQE", _DFT
    PARENT_INTENT = Intent(method=descriptor("PBE"))

    def intent_from_input(self, inp):
        return self.PARENT_INTENT


class _QEL(_QE):
    """``_QE`` with a per-functional dispersion limit (the key ``_r_dispersion`` looks up)."""
    NAME, LABEL, RECORD = "_p8qel", "FAKEQEL", dict(_DFT, dispersion_limits={("D3BJ", "B3LYP"): LIMIT})


def _series(n, drift):
    if drift:
        return tuple(-10.0 + 0.1 * i for i in range(n)), tuple(100.0 + 0.5 * i for i in range(n))
    noise = (0.02, -0.01, 0.03, -0.02, 0.0, 0.01, -0.03)
    return (tuple(-10.0 + (2.0 if i < 8 else 0.0) / (i + 1) + noise[i % 7] for i in range(n)),
            tuple(100.0 + (5.0 if i < 8 else 0.0) / (i + 1) + 2 * noise[(i + 3) % 7] for i in range(n)))


class _MD(_ClassicalMixin, _Standin):
    """A classical code with the ``dynamics`` facet: one trajectory of ``N`` frames per run."""
    NAME, LABEL = "_p8md", "FAKEMD"
    RECORD = dict(domain=frozenset({"classical"}), facets=frozenset({"dynamics", "forcefield"}), drive="batch",
                  model_kind="forcefield", periodicities={d: ("supported", "") for d in range(4)},
                  calc_kinds={k: ("supported", "") for k in ("OPT", "FREQ", "MD")},
                  method_classes={"forcefield": ("supported", "")},
                  models={"forcefield": base.ModelSupport(("UFF",), "native")},
                  ensembles={"nvt": ("supported", "")}, thermostats={"langevin": ("supported", "")})
    N = 40
    DRIFT = False

    def trajectory_of(self, run):
        return TrajectoryRef(path=str(Path(run.work_dir) / "traj.xyz"), fmt="extxyz", sha256="ab" * 32,
                             n_frames=self.N, time_ps=(0.0, (self.N - 1) * 0.001), stride_fs=1.0,
                             pbc=(True, True, True), variable_cell=True, code=self.NAME)

    def thermo_series(self, run):
        energy, volume = _series(self.N, self.DRIFT)
        return FrameSummary(time_ps=tuple(i * 0.001 for i in range(self.N)),
                            series={"potential_energy_ev": energy, "volume_a3": volume})

    def frame(self, run, i):
        return dataclasses.replace(DIAMOND, velocities=VELOCITIES, provenance=(("code", self.NAME),))


STANDINS = (_QE, _QEL, _MD)


@pytest.fixture
def standins(monkeypatch):
    """Registers the stand-ins through an importable stub module; unregisters them on teardown."""
    stub = types.ModuleType(STUB)
    for cls in STANDINS:
        setattr(stub, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, STUB, stub)
    for cls in STANDINS:
        codes.register(codes.CodeEntry(cls.NAME, f"{STUB}:{cls.__name__}", cls.LABEL))
    monkeypatch.setattr(codes_handoff, "_KMESH_CHILDREN", codes_handoff._KMESH_CHILDREN | {_QE.NAME, _QEL.NAME})
    try:
        yield {cls.NAME: codes.get(cls.NAME) for cls in STANDINS}
    finally:
        for cls in STANDINS:
            codes._unregister(cls.NAME)


def fake_run(tmp_path, code, *, status="completed", output=True, inp=True, job="run"):
    d = tmp_path / ("%s_%s_%s" % (code, job, status))
    d.mkdir()
    if output:
        (d / (job + ".out")).write_text(json.dumps({"p8_output": code, "status": status,
                                                    "structure": DIAMOND.to_dict()}))
    if inp:
        (d / (job + ".in")).write_text(json.dumps({"p8_input": code}))
    return RunHandle("mat1", code=code, work_dir=str(d), job_name=job)


def crystal_run(tmp_path, src, stem, suffixes=(".d12", ".out"), tag=""):
    d = tmp_path / ("crystal_%s%s" % (stem, tag))
    d.mkdir()
    for suffix in suffixes:
        shutil.copy(src / (stem + suffix), d / (stem + suffix))
    return RunHandle("mat1", code="crystal", work_dir=str(d), job_name=stem)


def spec(code, kind, method="B3LYP", **settings):
    return CalculationSpec(method=descriptor(method), calc_type=kind, code=code, settings=settings)


def crystal_child(kind, **settings):
    """A CRYSTAL child with ``dia_opt.d12``'s own method (``B3LYP-D3``: ``D3BJ``)."""
    return spec("crystal", kind, "B3LYP-D3", **settings)


def child_structure(parent, child):
    """The structure ``check_handoff`` hands to step 2 (a parent without magnetic moments)."""
    s, choice, _ = codes_handoff.parent_structure(parent)
    return structure_for_child(s, child_code=child.code, parent_ref=parent.calc_id or parent.job_name,
                               parent_code=parent.code, magmom_source="none",
                               same_md_code=choice is not None and parent.code == child.code)


def run_ctx(parent, ctx=None):
    return dataclasses.replace(ctx or OfferContext(), source="run", parent_code=parent.code)


# --- 1. structure_for_child (I6, H1, H2) ---------------------------------------------------------

def test_structure_for_child_copies_and_records():
    parent = dataclasses.replace(DIAMOND, magmoms=(1.5, -1.5), velocities=VELOCITIES, charge=1, n_unpaired=0)
    before = parent.to_dict()
    s = structure_for_child(parent, child_code="qe", parent_ref="calc-7", parent_code="crystal",
                            magmom_source="mulliken")
    assert s is not parent and parent.to_dict() == before
    assert s.provenance == (("parent", "calc-7"), ("code", "crystal"), ("handoff_to", "qe"),
                            ("magmom_source", "mulliken"))
    assert s.magmoms == (1.5, -1.5) and s.velocities == ()
    for name in ("numbers", "positions", "lattice", "labels", "charge", "n_unpaired", "symmetry", "groups",
                 "bonds", "origin"):
        assert getattr(s, name) == getattr(parent, name), name
    assert s.pbc == parent.pbc


def test_structure_for_child_velocities_and_moments():
    parent = dataclasses.replace(DIAMOND, magmoms=(0.5, 0.5), velocities=VELOCITIES)
    same = structure_for_child(parent, child_code="lammps", same_md_code=True, magmom_source="site_moments")
    assert same.velocities == VELOCITIES and same.magmoms == (0.5, 0.5)
    none = structure_for_child(parent, child_code="lammps")
    assert none.velocities == () and none.magmoms == ()
    assert none.provenance == (("handoff_to", "lammps"), ("magmom_source", "none"))


def test_structure_for_child_keeps_a_parent_code_entry():
    parent = DIAMOND.with_provenance(("code", "crystal"))
    s = structure_for_child(parent, child_code="qe", parent_code="crystal")
    assert [v for k, v in s.provenance if k == "code"] == ["crystal"]


@pytest.mark.parametrize("kwargs", [
    {"parent": "not a structure", "child_code": "qe"},
    {"parent": DIAMOND, "child_code": ""},
    {"parent": DIAMOND, "child_code": "qe", "magmom_source": "guess"},
])
def test_structure_for_child_refuses_bad_arguments(kwargs):
    parent = kwargs.pop("parent")
    with pytest.raises(ValueError, match="I6"):
        structure_for_child(parent, **kwargs)


def test_structure_for_child_never_detects_dimensionality(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a detector ran")
    monkeypatch.setattr("mace.preopt.core.vacuum_axes", boom)
    slab = Structure.from_cell((6, 6), ((0.0, 0.0, 0.0), (1.23, 0.71, 0.0)),
                               ((2.46, 0.0, 0.0), (-1.23, 2.13, 0.0), None), pbc=(True, True, False))
    s = structure_for_child(slab, child_code="qe")
    assert s.pbc == (True, True, False) and s.lattice == slab.lattice


# --- 2. map_intent (CORE §8 ME3-ME5, §4 K4) ----------------------------------------------------

class _Ladder:
    """An in-test LadderData: names equal ignoring case; HSESOL3C's base is HSEsol."""
    BASE = {"HSESOL3C": "HSEsol"}

    def equivalent(self, a, b):
        return a.upper() == b.upper()

    def base(self, name):
        return self.BASE.get(name.upper())

    def family(self, name):
        return None

    def closeness(self, name):
        return ()

    def rung(self, name):
        return None

    def default_for(self, rung):
        return None


LADDER = _Ladder()
QE_CANDS = [MethodDescriptor("dft", n, rung=r, source="qe")
            for n, r in (("PBE", "GGA"), ("HSE06", "hybrid"), ("HSEsol", "hybrid"), ("PBE0", "hybrid"))]
CUBIC = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


def mapped(parent, *, disp=frozenset({"D3BJ", "D3ZERO"}), corr=frozenset(), cands=QE_CANDS, **kw):
    """``map_intent`` to "qe"; the same result for every order of the candidates (ME3)."""
    results = {map_intent(parent, parent_code="crystal", child_code="qe", data=LADDER, child_candidates=list(p),
                          supported_dispersion=disp, supported_corrections=corr, child_label="QE", **kw)
               for p in itertools.permutations(cands)}
    assert len(results) == 1, "the result depends on the candidate order"
    return results.pop()


def test_ladder_stand_in_is_ladder_data():
    assert isinstance(LADDER, LadderData)


def test_map_intent_same_code_returns_the_parent():
    parent = Intent(method=descriptor("PBE0-D3"), spin_mode="2c", charge=1,
                    kmesh=KMesh(grid=(4, 4, 4), cell=CUBIC))
    m = map_intent(parent, parent_code="qe", child_code="qe", data=LADDER, child_candidates=[],
                   supported_dispersion=frozenset(), supported_corrections=frozenset(), child_cell=CUBIC,
                   child_pbc=(True, True, True))
    assert m.intent is parent and m == IntentMapping(parent, (), (), ())


def test_map_intent_hsesol3c_to_qe_worked_example():
    m = mapped(Intent(method=descriptor("HSESOL3C")))
    assert banner_lines(m.substitutions) == [
        "HSESOL3C becomes its base functional HSEsol in QE",
        "QE has no D3BJ-3B dispersion: D3BJ from the same family is used instead; the three-body dispersion term "
        "is dropped",
        "Warning: the gCP correction does not cross codes",
        "Warning: basis sets and pseudopotentials never cross codes"]
    assert (m.intent.method.name, m.intent.method.dispersion, m.intent.method.corrections) == ("HSEsol", "D3BJ", ())
    assert m.not_carried == () and m.notes == ()


@pytest.mark.parametrize("disp, kept, steps", [
    (frozenset({"D3BJ"}), "D3BJ", []),
    (frozenset({"D3ZERO"}), "D3ZERO", [("dispersion", "D3BJ", "D3ZERO", "variant", False)]),
    (frozenset(), None, [("dispersion", "D3BJ", None, "dropped", True)]),
])
def test_map_intent_carries_the_d3bj_dispersion(disp, kept, steps):
    m = mapped(Intent(method=descriptor("PBE0-D3")), disp=disp)
    assert descriptor("PBE0-D3").dispersion == "D3BJ"
    assert m.intent.method.name == "PBE0" and m.intent.method.dispersion == kept
    assert [(s.part, s.source, s.target, s.step, s.warning) for s in m.substitutions] == steps


def test_map_intent_keeps_every_d3_variant_dispersion():
    seen = 0
    for d in descriptors("dft"):
        variant = descriptor(d.name + "-D3")
        if variant is None or variant.dispersion is None:
            continue
        if d.name == "wB97X":    # pending Marcus (wB97X-D3 damping; backlog)
            continue
        cand = dataclasses.replace(d, source="qe")
        m = mapped(Intent(method=variant), disp=frozenset({variant.dispersion}), cands=[cand])
        assert m.intent.method == dataclasses.replace(cand, dispersion=variant.dispersion), d.name
        assert m.substitutions == (), d.name
        seen += 1
    assert seen >= 5


def test_map_intent_not_applicable_leaves_the_method():
    for parent in (Intent(method=descriptor("UFF")), Intent()):
        m = mapped(parent)
        assert m.intent.method is None and m.not_carried == ("method",) and m.substitutions == ()


def test_map_intent_copies_spin_charge_unpaired_md():
    md = MDIntent()
    m = mapped(Intent(method=descriptor("PBE"), spin_mode="closed", charge=-1, n_unpaired=2, md=md))
    assert (m.intent.spin_mode, m.intent.charge, m.intent.n_unpaired, m.intent.md) == ("closed", -1, 2, md)


@pytest.mark.parametrize("child_cell", [CUBIC, ((4.4, 0.0, 0.0), (0.0, 4.4, 0.0), (0.0, 0.0, 4.4))])
def test_map_intent_maps_the_kmesh(child_cell):
    mesh = KMesh(grid=(6, 6, 6), cell=CUBIC, gilat=12)
    want, notes = map_kmesh(mesh, child_cell, (True, True, True))
    m = mapped(Intent(method=descriptor("PBE"), kmesh=mesh), child_cell=child_cell, child_pbc=(True, True, True))
    assert m.intent.kmesh == want and m.notes == tuple(notes) and m.not_carried == ()
    assert all(s.part != "kmesh" for s in m.substitutions)


def test_map_intent_spacing_only_mesh_is_mapped():
    mesh = KMesh(grid=(6, 6, 6), spacing=0.2)
    want, notes = map_kmesh(mesh, CUBIC, (True, True, True))
    m = mapped(Intent(method=descriptor("PBE"), kmesh=mesh), child_cell=CUBIC, child_pbc=(True, True, True))
    assert m.intent.kmesh == want and m.notes == tuple(notes)


def test_map_intent_mesh_without_cell_or_spacing_is_not_carried():
    mesh = KMesh(grid=(12, 12, 12), gilat=24, rule="crystal:shrink")
    m = mapped(Intent(method=descriptor("PBE"), kmesh=mesh), child_cell=CUBIC, child_pbc=(True, True, True))
    assert m.intent.kmesh is None and m.not_carried == ("k mesh",) and m.notes == (KMESH_NOT_CARRIED,)


def test_map_intent_turns_only_k4_into_not_carried():
    """A parent mesh with a cell but no periodic axis is K4 (not carried); any other error propagates."""
    mesh = KMesh(grid=(1, 1, 1), cell=CUBIC, pbc=(False, False, False))
    m = mapped(Intent(method=descriptor("PBE"), kmesh=mesh), child_cell=CUBIC, child_pbc=(True, True, True))
    assert m.intent.kmesh is None and m.not_carried == ("k mesh",) and m.notes == (KMESH_NOT_CARRIED,)
    with pytest.raises(ValueError) as exc:
        mapped(Intent(method=descriptor("PBE"), kmesh=KMesh(grid=(6, 6, 6), cell=CUBIC)),
               child_cell=CUBIC[:2], child_pbc=(True, True, True))
    assert not str(exc.value).startswith("K4:")


# --- 3. the ladder data (CARRY 4)----------------------------------------------------------------

def test_functional_equiv_is_empty_and_read_only():
    assert codes_handoff.FUNCTIONAL_EQUIV == {}
    with pytest.raises(TypeError):
        codes_handoff.FUNCTIONAL_EQUIV["HSE06"] = {"qe": "HSE06"}


def test_ladder_data_answers():
    data = codes_handoff.ladder_data("crystal", "x")
    assert isinstance(data, LadderData)
    assert data.equivalent("HSE06", "HSE06") is False
    assert (data.base("HSESOL3C"), data.family("PBE"), data.rung("PBE"), data.default_for("GGA")) == (None,) * 4
    assert tuple(data.closeness("PBE")) == ()


def test_ladder_data_matches_names_without_data():
    m = mapped(Intent(method=descriptor("PBE0")), cands=QE_CANDS)
    real = map_intent(Intent(method=descriptor("PBE0")), parent_code="crystal", child_code="qe",
                      data=codes_handoff.ladder_data("crystal", "qe"), child_candidates=QE_CANDS,
                      supported_dispersion=frozenset(), supported_corrections=frozenset(), child_label="QE")
    assert real == m and real.intent.method.name == "PBE0"
    rung = map_intent(Intent(method=descriptor("B3LYP")), parent_code="crystal", child_code="qe",
                      data=codes_handoff.ladder_data("crystal", "qe"), child_candidates=QE_CANDS,
                      supported_dispersion=frozenset(), supported_corrections=frozenset(), child_label="QE")
    assert rung.intent.method is not None and rung.intent.method.rung == "hybrid"


def test_no_expectation_names_the_pending_functional():
    needle = "wB97" + "X"
    lines = [ln for ln in Path(__file__).read_text(encoding="utf-8").splitlines() if needle in ln]
    assert len(lines) == 1 and "pending Marcus" in lines[0], lines


# --- 4-5. check_handoff order 1-6 with stand-ins -------------------------------------------------

def test_step1_no_output(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe", output=False)
    v = codes_handoff.check_handoff(parent, spec("_p8qel", "SP"))
    assert v.status == "refused" and v.structure is None
    assert [r.reason for r in v.refusals] == [codes_handoff.NO_PARENT_OUTPUT.format(parent="FAKEQE", job="run")]


def test_step1_not_completed(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe", status="failed")
    v = codes_handoff.check_handoff(parent, spec("_p8qel", "SP"))
    assert [r.reason for r in v.refusals] == [
        codes_handoff.PARENT_NOT_COMPLETED.format(parent="FAKEQE", job="run", status="failed")]
    assert v.refusals[0].category == "handoff"


def test_step1_unknown_parent_code(standins, tmp_path):
    parent = RunHandle("mat1", code="no_such_code_p8", work_dir=str(tmp_path), job_name="run")
    v = codes_handoff.check_handoff(parent, spec("_p8qel", "SP"))
    assert v.status == "refused" and v.refusals[0].axis == "source" and "no_such_code_p8" in v.refusals[0].reason


def test_step2_refusal_is_offers_object(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe")
    child = spec("_p8qel", "ELASTIC")
    ctx = OfferContext(charge=0)
    v = codes_handoff.check_handoff(parent, child, ctx=ctx)
    want = base.offer(child.code, child.calc_type, child_structure(parent, child), intent_of(child),
                      ctx=run_ctx(parent, ctx))
    assert isinstance(want, Refusal) and v.refusals == (want,)


def test_step3_accepts_handoff(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe")
    v = codes_handoff.check_handoff(parent, spec("_p8qel", "SP", p8_refuse_handoff=True))
    assert [r.reason for r in v.refusals] == ["FAKEQEL needs files of its own FAKEQEL run"]


def test_step4_properties_child_of_a_foreign_parent(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe")
    v = codes_handoff.check_handoff(parent, spec("_p8qel", "BAND"))
    r, = v.refusals
    assert r.reason == codes_handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="FAKEQEL", parent="FAKEQE")
    assert (r.fix, v.inserts, r.axis, r.value, r.code, r.category) == (
        "SP@_p8qel", ("SP@_p8qel",), "source", "_p8qe", "_p8qel", "handoff")
    assert v.asks == ()


def test_steps_1_and_2_the_first_wins(standins, tmp_path):
    v = codes_handoff.check_handoff(fake_run(tmp_path, "_p8qe", output=False), spec("_p8qel", "ELASTIC"))
    assert [r.reason for r in v.refusals] == [codes_handoff.NO_PARENT_OUTPUT.format(parent="FAKEQE", job="run")]


def test_steps_2_and_3_the_first_wins(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe")
    child = spec("_p8qel", "ELASTIC", p8_refuse_handoff=True)
    v = codes_handoff.check_handoff(parent, child)
    assert v.refusals == (base.offer(child.code, child.calc_type, child_structure(parent, child), intent_of(child),
                                     ctx=run_ctx(parent)),)


def test_steps_3_and_4_the_first_wins(standins, tmp_path):
    v = codes_handoff.check_handoff(fake_run(tmp_path, "_p8qe"), spec("_p8qel", "BAND", p8_refuse_handoff=True))
    assert [r.reason for r in v.refusals] == ["FAKEQEL needs files of its own FAKEQEL run"] and v.inserts == ()


def test_foreign_ok_edge(standins, tmp_path):
    v = codes_handoff.check_handoff(fake_run(tmp_path, "_p8qe"), spec("_p8qel", "SP"))
    assert v.status == "ok" and v.intent.method.name == "PBE" and v.substitutions == ()
    assert ("parent", "run") in v.structure.provenance and ("handoff_to", "_p8qel") in v.structure.provenance


@pytest.mark.parametrize("bad", [{"freq_geometry": "maybe"}, {"ctx": "ctx"}, {"frame": "last"}])
def test_bad_arguments(standins, tmp_path, bad):
    with pytest.raises(ValueError):
        codes_handoff.check_handoff(fake_run(tmp_path, "_p8qe"), spec("_p8qel", "FREQ"), **bad)
    with pytest.raises(ValueError):
        codes_handoff.check_handoff("parent", spec("_p8qel", "SP"))


# --- 6. step 5: the FREQ geometry ask -------------------------------------------------------------

def test_freq_after_a_foreign_parent(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe")
    child = spec("_p8qel", "FREQ")
    v = codes_handoff.check_handoff(parent, child)
    question = codes_handoff.FREQ_QUESTION.format(child="FAKEQEL", source="a FAKEQE run")
    assert v.status == "ask" and v.asks == (Ask("freq_geometry", question, ("reoptimize", "direct"), "reoptimize"),)
    assert v.intent.method.name == "PBE"            # step 6 still runs
    direct = codes_handoff.check_handoff(parent, child, freq_geometry="direct")
    assert direct.status == "ok" and codes_handoff.FREQ_DIRECT in direct.notes and direct.inserts == ()
    reopt = codes_handoff.check_handoff(parent, child, freq_geometry="reoptimize")
    assert reopt.status == "ok" and reopt.inserts == ("OPT@_p8qel",)
    assert codes_handoff.FREQ_REOPTIMIZE.format(child="FAKEQEL") in reopt.notes


def test_freq_after_a_trajectory_parent(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8md")
    v = codes_handoff.check_handoff(parent, spec("_p8qe", "FREQ"))
    assert v.status == "ask" and v.asks[0].question == codes_handoff.FREQ_QUESTION.format(
        child="FAKEQE", source="an MD frame")
    direct = codes_handoff.check_handoff(parent, spec("_p8qe", "FREQ"), freq_geometry="direct")
    assert direct.status == "geometry_only" and codes_handoff.FREQ_DIRECT in direct.notes


def test_no_freq_ask_on_a_same_code_scf_parent(standins, tmp_path):
    v = codes_handoff.check_handoff(fake_run(tmp_path, "_p8qe"), spec("_p8qe", "FREQ"))
    assert v.status == "ok" and v.asks == ()


# --- 7. a trajectory parent seeding an electronic child -----------------------------------------

def test_trajectory_parent_gives_geometry_only(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8md")
    md = standins["_p8md"]
    v = codes_handoff.check_handoff(parent, spec("_p8qe", "SP"))
    choice = select_frames(md.trajectory_of(parent), md.thermo_series(parent), FrameRule("representative"))
    assert choice.method == "mser5"
    assert v.status == "geometry_only" and v.frame == choice and v.not_carried == ("method",)
    assert v.intent == intent_of(spec("_p8qe", "SP")) and v.kmesh is None and v.substitutions == ()
    i = choice.indices[0]
    for pair in choice.as_provenance(i) + (("trajectory_sha256", "ab" * 32), ("magmom_source", "none")):
        assert pair in v.structure.provenance
    assert v.structure.velocities == ()


def test_frame_rule_that_does_not_fit_is_a_step1_refusal(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8md")
    md = standins["_p8md"]
    rule = FrameRule("index", index=_MD.N + 5)
    with pytest.raises(IndexError) as exc:
        select_frames(md.trajectory_of(parent), md.thermo_series(parent), rule)
    want = codes_handoff.FRAME_NOT_AVAILABLE.format(rule=rule.text(), parent="FAKEMD", job="run", why=str(exc.value))
    v = codes_handoff.check_handoff(parent, spec("_p8qe", "SP"), frame=rule)
    assert v.status == "refused" and [r.reason for r in v.refusals] == [want]
    r, = v.refusals
    assert (r.axis, r.value, r.code, r.category) == ("source", "_p8md", "_p8md", "handoff")
    assert base.lint_reason(r.reason) == []
    with pytest.raises(RefusedError):
        codes_handoff.parent_structure(parent, frame=rule)
    last = FrameRule("index", index=-1)
    v = codes_handoff.check_handoff(parent, spec("_p8qe", "SP"), frame=last)
    assert v.status == "geometry_only" and v.frame.indices == (_MD.N - 1,)
    same = codes_handoff.check_handoff(parent, CalculationSpec(method=descriptor("UFF"), calc_type="OPT",
                                                               code="_p8md"), frame=last)
    assert same.status == "ok" and same.frame.indices == (_MD.N - 1,)


def test_geometry_only_lists_a_dropped_k_mesh(standins, monkeypatch, tmp_path):
    """A parent mesh map_kmesh could carry is still dropped on a geometry_only edge, and listed."""
    mesh = KMesh(grid=(6, 6, 6), cell=DIAMOND.lattice)
    monkeypatch.setattr(_QE, "PARENT_INTENT", Intent(method=descriptor("PBE"), kmesh=mesh))
    parent = fake_run(tmp_path, "_p8qe")
    child = CalculationSpec(method=descriptor("UFF"), calc_type="OPT", code="_p8md")
    structure = child_structure(parent, child)
    caps = codes.get("_p8md").capabilities
    m = map_intent(_QE.PARENT_INTENT, parent_code="_p8qe", child_code="_p8md", data=codes_handoff.ladder_data(
        "_p8qe", "_p8md"), child_candidates=codes_handoff._candidates(caps, descriptor("PBE")),
        supported_dispersion=caps.dispersion, supported_corrections=caps.corrections, child_cell=structure.lattice,
        child_pbc=structure.pbc, child_label="FAKEMD")
    assert m.intent.method is None and m.intent.kmesh is not None and m.not_carried == ("method",)
    v = codes_handoff.check_handoff(parent, child)
    assert v.status == "geometry_only" and v.not_carried == ("method", "k mesh")
    assert v.kmesh is None and v.intent == intent_of(child) and v.substitutions == ()
    _, mesh_notes = map_kmesh(mesh, structure.lattice, structure.pbc)
    assert not set(mesh_notes) & set(v.notes) and KMESH_NOT_CARRIED not in v.notes


def test_trajectory_parent_fallback_and_last(standins, tmp_path, monkeypatch):
    parent = fake_run(tmp_path, "_p8md")
    monkeypatch.setattr(_MD, "DRIFT", True)
    v = codes_handoff.check_handoff(parent, spec("_p8qe", "SP"))
    assert v.frame.method == "fallback_last" and v.frame.indices == (_MD.N - 1,)
    assert any(n.startswith("no equilibrated part found") for n in v.notes) and v.notes[:1] == v.frame.notes
    last = codes_handoff.check_handoff(parent, spec("_p8qe", "SP"), frame=FrameRule("last"))
    assert last.frame.indices == (_MD.N - 1,) and ("frame_rule", "last") in last.structure.provenance


def test_same_md_code_keeps_velocities(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8md")
    child = CalculationSpec(method=descriptor("UFF"), calc_type="OPT", code="_p8md")
    v = codes_handoff.check_handoff(parent, child)
    assert v.status == "ok" and v.structure.velocities == VELOCITIES


def test_frame_rule_ignored_for_a_non_trajectory_parent(standins, tmp_path):
    s, choice, notes = codes_handoff.parent_structure(fake_run(tmp_path, "_p8qe"), frame=FrameRule("last"))
    assert choice is None and notes == (codes_handoff.FRAME_IGNORED.format(rule="last"),)
    assert s == DIAMOND


def test_parent_structure_refuses_without_a_structure(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe", output=False, inp=False)
    with pytest.raises(RefusedError) as exc:
        codes_handoff.parent_structure(parent)
    r, = exc.value.refusals
    assert r.reason == codes_handoff.NO_PARENT_STRUCTURE.format(parent="FAKEQE", job="run")
    assert (r.axis, r.value, r.category) == ("source", "_p8qe", "handoff")


# --- 8. CRYSTAL parents --------------------------------------------------------------------------

def test_crystal_to_crystal_h1(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("H1: a same-code edge mapped its intent or k mesh")
    monkeypatch.setattr(core_handoff, "map_intent", boom)
    monkeypatch.setattr("mace.core.kmesh.map_kmesh", boom)
    child = crystal_child("SP")
    v = codes_handoff.check_handoff(crystal_run(tmp_path, EXISTING, "dia_opt"), child)
    assert v.status == "ok" and v.substitutions == () and v.kmesh is None and v.not_carried == ()
    assert v.intent == intent_of(child) and v.refusals == () and v.asks == ()
    assert v.structure.pbc == (True, True, True) and ("handoff_to", "crystal") in v.structure.provenance


def test_crystal_2d_parent_keeps_its_periodicity(tmp_path):
    v = codes_handoff.check_handoff(crystal_run(tmp_path, LOW_DIM, "graphene_lg47"), crystal_child("SP"))
    assert v.status == "ok" and v.structure.pbc == (True, True, False)


def _crystal_d12_module(name):
    import importlib
    return importlib.import_module("mace.codes.crystal.d12." + name)


def test_crystal_step1_module_child(tmp_path):
    parent = crystal_run(tmp_path, EXISTING, "stopped_opt")
    out = str(Path(parent.work_dir) / "stopped_opt.out")
    want = _crystal_d12_module("d12_calc_elastic").parent_refusals(out)
    v = codes_handoff.check_handoff(parent, crystal_child("ELASTIC"))
    assert want and [(r.value, r.reason) for r in v.refusals] == want
    assert all((r.axis, r.code, r.category) == ("source", "crystal", "handoff") for r in v.refusals)


def test_crystal_step1_foreign_child(standins, tmp_path):
    from mace.phonopy_bridge.parent import run_refusals
    from mace.utils.calc_detection import is_frequency_output, is_optimization_output
    parent = crystal_run(tmp_path, EXISTING, "stopped_opt")
    text = (Path(parent.work_dir) / "stopped_opt.out").read_text(errors="replace")
    want = run_refusals(text, is_optimization_output(text), is_frequency_output(text),
                        why=codes_handoff.FOREIGN_CHILD_WHY, freq_hint="")
    v = codes_handoff.check_handoff(parent, spec("_p8qe", "SP"))
    assert want and [(r.value, r.reason) for r in v.refusals] == want


def test_crystal_step1_slab_with_too_many_cycles(standins, tmp_path):
    v = codes_handoff.check_handoff(crystal_run(tmp_path, EXAMPLES, "graphene_slab_sp"), spec("_p8qe", "SP"))
    assert v.status == "refused" and "SCF_NOT_CONVERGED" in [r.value for r in v.refusals]


def test_crystal_step1_deck_as_a_properties_parent(tmp_path):
    from mace.gui.setup import deck_properties_refusal
    parent = crystal_run(tmp_path, EXISTING, "dia_opt", suffixes=(".d12",), tag="_deck")
    v = codes_handoff.check_handoff(parent, crystal_child("BAND"))
    deck = str(Path(parent.work_dir) / "dia_opt.d12")
    assert [r.reason for r in v.refusals] == [deck_properties_refusal(deck, "BAND")]


def test_crystal_deck_seeds_an_scf_child(tmp_path):
    pytest.importorskip("ase")
    parent = crystal_run(tmp_path, EXISTING, "dia_opt", suffixes=(".d12",), tag="_deck")
    v = codes_handoff.check_handoff(parent, crystal_child("SP"))
    assert v.status == "ok" and v.structure is not None


# --- 9. a CRYSTAL child of a foreign parent ------------------------------------------------------

def test_crystal_accepts_every_parent(standins, tmp_path):
    parent = fake_run(tmp_path, "_p8qe")
    child = crystal_child("SP")
    assert codes.get("crystal").accepts_handoff(child, parent, parent.code) == []
    v = codes_handoff.check_handoff(parent, child)
    assert v.status == "ok" and v.intent.method.name == "PBE"


# --- 10. the spin-mode rule (CARRY 1) ------------------------------------------------------------

def test_properties_child_keeps_its_own_spin_mode(monkeypatch, tmp_path):
    from mace.codes.crystal.backend import CrystalBackend
    from mace.gui.setup import soc_schema
    calls = []

    def two_component(self, inp):
        calls.append(inp)
        return Intent(spin_mode="2c")
    monkeypatch.setattr(CrystalBackend, "intent_from_input", two_component)
    parent = crystal_run(tmp_path, EXISTING, "dia_opt")
    ctx = OfferContext(spin_mode="2c")
    for kind in ("BAND", "DOSS"):
        v = codes_handoff.check_handoff(parent, crystal_child(kind), ctx=ctx)
        assert v.status != "refused", (kind, v.refusals)
        assert v.intent.spin_mode == "collinear", kind
    assert calls == []
    live = codes_handoff.check_handoff(parent, crystal_child("BAND", spin_mode="2c"), ctx=ctx)
    assert [r.reason for r in live.refusals] == [soc_schema()["not_for"]["BAND"]]


# --- 11. texts -----------------------------------------------------------------------------------

SAMPLES = {"parent": "CRYSTAL", "job": "dia_opt", "status": "failed", "kind": "BAND", "child": "QE",
           "source": "a CRYSTAL run", "rule": "representative:d=0.3",
           "why": "frame index 45 is out of range for 40 frames (valid: -40 to 39)",
           "m": "25", "n": "50", "name": "PBE", "rows": "1", "atoms": "2"}


def _constants():
    out = {name: value for name, value in vars(codes_handoff).items()
           if re.fullmatch(r"[A-Z][A-Z0-9_]*", name) and isinstance(value, str)}
    out["KMESH_NOT_CARRIED"] = KMESH_NOT_CARRIED
    return out


def test_texts_pass_lint_reason():
    texts = _constants()
    assert {"NO_PARENT_OUTPUT", "PARENT_NOT_COMPLETED", "NO_PARENT_STRUCTURE", "FRAME_IGNORED",
            "RESTART_NEEDS_SAME_CODE", "FREQ_QUESTION", "FREQ_DIRECT", "FREQ_REOPTIMIZE", "FOREIGN_CHILD_WHY",
            "KMESH_NOT_CARRIED", "FRAME_NOT_AVAILABLE"} <= set(texts)
    for name, text in texts.items():
        fields = {f for _, f, _, _ in string.Formatter().parse(text) if f}
        assert fields <= set(SAMPLES), name
        assert base.lint_reason(text.format(**SAMPLES)) == [], name


# --- 12. imports ---------------------------------------------------------------------------------

def test_import_loads_no_heavy_module():
    code = ("import json, sys\nfrom pathlib import Path\nimport mace.codes.handoff\n"
            "d12 = str(Path(%r) / 'Crystal_d12')\n"
            "names = [n for n, m in sys.modules.items() if n.split('.')[0] == 'numpy' or n.startswith("
            "('mace.gui', 'mace.phonopy_bridge', 'mace.utils')) or str(getattr(m, '__file__', '') or '')"
            ".startswith(d12)]\nprint(json.dumps(sorted(names)))\n" % str(REPO_ROOT))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=minimal_env(),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == []


# --- 13. step 6b: the final intent is offered ----------------------------------------------------

def _mapping(parent, child, p_intent, structure):
    caps = codes.get(child.code).capabilities
    return map_intent(p_intent, parent_code=parent.code, child_code=child.code,
                      data=codes_handoff.ladder_data(parent.code, child.code),
                      child_candidates=[descriptor("B3LYP"), descriptor("PBE")],
                      supported_dispersion=caps.dispersion, supported_corrections=caps.corrections,
                      child_cell=structure.lattice, child_pbc=structure.pbc, child_label=codes.get(child.code).label)


def test_step6b_a_two_component_parent_runs_collinear(standins, monkeypatch, tmp_path):
    """C3 (QE.md QC1; MIXED §2.7): a 2c parent into a child without 2c is carried collinear with a warning, no
    longer refused at 6b."""
    from mace.codes.crystal.backend import CrystalBackend
    from mace.core.refusal import SPIN_MODE_NOT_CARRIED
    p_intent = Intent(method=descriptor("B3LYP-D3"), spin_mode="2c")
    monkeypatch.setattr(CrystalBackend, "intent_from_input", lambda self, inp: p_intent)
    parent = crystal_run(tmp_path, EXISTING, "dia_opt")
    child = spec("_p8qe", "SP")
    v = codes_handoff.check_handoff(parent, child)
    assert v.status == "ok" and v.intent.spin_mode == "collinear" and v.intent.method.name == "B3LYP"
    assert banner_lines(v.substitutions) == ["Warning: " + SPIN_MODE_NOT_CARRIED.format(child="FAKEQE")]
    structure = child_structure(parent, child)
    m = _mapping(parent, child, p_intent, structure)
    assert m.intent.spin_mode == "2c"                       # without supported_spin_modes: copied as before
    freq = codes_handoff.check_handoff(parent, spec("_p8qe", "FREQ"))        # the FREQ ask is still asked
    assert freq.status == "ask" and [a.id for a in freq.asks] == ["freq_geometry"]


def test_step6b_a_dispersion_outside_the_limits_is_dropped_or_refused(standins, tmp_path):
    """Ruling 5: the limited pair is dropped with the limit text by default; refuse keeps it for 6b's refusal."""
    from mace.core.refusal import DISPERSION_LIMIT_DROPPED
    parent = crystal_run(tmp_path, EXISTING, "dia_opt")
    limited = codes_handoff.check_handoff(parent, spec("_p8qel", "SP"))
    assert limited.status == "ok" and limited.intent.method.dispersion is None
    assert banner_lines(limited.substitutions) == ["Warning: " + DISPERSION_LIMIT_DROPPED.format(limit=LIMIT,
                                                                                                 family="D3")]
    refused = codes_handoff.check_handoff(parent, spec("_p8qel", "SP", handoff={"dispersion_drop": "refuse"}))
    assert refused.status == "refused" and [r.reason for r in refused.refusals] == [LIMIT]
    free = codes_handoff.check_handoff(parent, spec("_p8qe", "SP"))
    assert free.status == "ok" and free.intent.method.name == "B3LYP" and free.intent.method.dispersion == "D3BJ"
    assert free.not_carried == ("k mesh",) and KMESH_NOT_CARRIED in free.notes
