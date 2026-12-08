"""The screening funnel's hand-off (BUILDER §9 BK72, §15.10): ``mace.builder.funnel.to_workflow`` and
``mace.builder.kinds.funnel``.

Independent sources (V2):
- the screening numbers (energies per atom, volume changes, largest forces) are the test's own (``ENERGY``, ``DV``,
  ``FMAX``), written into a fake MLIP pre-screen run in PB-D1's format (``screen.json``, ``index.jsonl``,
  ``relaxed/``); the ranking order is the test's own sort of those numbers; the ranked index itself is made by the
  real ``screen.rank``;
- the candidates are the test's own cells, slabs, chains and molecules, run through the real enumeration job
  protocol (``mace.builder.jobs.run``) into a job folder; a CIF is checked atom for atom against the candidate file
  (or the relaxed file) read with ASE;
- the plan: ``mace workflow --spec … --write-plan`` (the CLI, a subprocess) on a hand-written spec with the same
  template and the same CIFs (the oracle), compared with the funnel spec's plan;
- the default template: the planner's own menu default ("3", ``planner.py`` "Select workflow template"),
  ``mace workflow --workflow``'s argparse default and New Workflow's draft (``workflow_dialog.js``), read from their
  sources;
- a deck from a 2D, 1D or 0D candidate: the real NewCifToD12 in batch mode with the plan's conversion settings, as
  the workflow's executor runs it; refusal texts: the contract's (BUILDER §15.10, BK68 verbatim).
"""
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mace.builder.base import BuilderKind, Placement

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
_HERE = "test_bld_funnel:"

# the test's own screening numbers, per candidate (V2): the ranking by energy is idx 1, 4, 2, 0, 3
ENERGY = (-3.10, -3.50, -3.30, -3.00, -3.40)
DV = (1.5, -0.4, 2.2, -3.1, 0.9)
FMAX = (0.020, 0.050, 0.010, 0.040, 0.030)
STUB_LABEL = "Stub LJ (tests) (GGA; MPtrj)"
STUB_REF = "MPtrj (stub)"


# --- the candidate sets, one per periodicity (canonical frame: the periodic axes first) -------------------------------

def _sets():
    """periodicity -> five (numbers, positions, lattice, pbc), distinct structures of one formula."""
    cubic = lambda a: [[a, 0, 0], [0, a, 0], [0, 0, a]]     # noqa: E731
    out = {3: [([11, 17], [[0, 0, 0], [a / 2] * 3], cubic(a), (True,) * 3) for a in (3.0, 3.1, 3.2, 3.3)]}
    rs = cubic(5.0)                                                       # rock salt: Fm-3m in its standard setting
    out[3].append(([11] * 4 + [17] * 4, [[0, 0, 0], [0, 2.5, 2.5], [2.5, 0, 2.5], [2.5, 2.5, 0], [2.5, 2.5, 2.5],
                                         [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5]], rs, (True,) * 3))
    hp = lambda a: [[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], None]   # noqa: E731
    out[2] = [([5, 7], [[0.0, 0.0, 0.0], [0.0, a / math.sqrt(3), dz]], hp(a), (True, True, False))
              for a, dz in ((2.50, 0.0), (2.55, 0.0), (2.60, 0.0), (2.50, 0.3), (2.65, 0.0))]
    out[1] = [([6, 6, 1, 1], [[0, 0, 0], [a / 2, 0.7, 0], [0, -1.09, 0], [a / 2, 1.79, 0]], [[a, 0, 0], None, None],
               (True, False, False)) for a in (2.40, 2.46, 2.50, 2.55, 2.60)]
    out[0] = [([8, 1, 1], [[0, 0, 0], [d, 0.586, 0], [-d, 0.586, 0]], [None] * 3, (False,) * 3)
              for d in (0.757, 0.770, 0.740, 0.790, 0.720)]
    return out


def _cands(periodicity):
    def fn(source, values, *, ctx=None, seed=None):
        from mace.core.structure import Structure
        for k, (numbers, pos, rows, pbc) in enumerate(_sets()[periodicity]):
            yield Structure.from_cell(numbers, pos, rows, pbc=pbc), {"k": k, "label": f"c{k}"}
    return fn


cands3, cands2, cands1, cands0 = (_cands(p) for p in (3, 2, 1, 0))


def cands_mixed(source, values, *, ctx=None, seed=None):
    """Three cells and two molecules (the mixed-periodicity case)."""
    from mace.core.structure import Structure
    s = _sets()
    for k, (numbers, pos, rows, pbc) in enumerate(s[3][:3] + s[0][:2]):
        yield Structure.from_cell(numbers, pos, rows, pbc=pbc), {"k": k}


def cands_estimate(source, values):
    from mace.builder.base import Estimate
    return Estimate(n_atoms=None, count=5)


FAKE_KINDS = tuple(BuilderKind(id=f"fakefunnel.c{p}d", title=f"Fake {p}D candidates", group="enumerate",
                               fn=f"{_HERE}cands{p}", estimate=_HERE + "cands_estimate", produces=(p,),
                               enumerates=True, placement=Placement("Build", order=960 + p, when="always"))
                   for p in (3, 2, 1, 0)) + (
    BuilderKind(id="fakefunnel.mixed", title="Fake mixed candidates", group="enumerate", fn=_HERE + "cands_mixed",
                estimate=_HERE + "cands_estimate", produces=(0, 3), enumerates=True,
                placement=Placement("Build", order=965, when="always")),)


def registry():
    from mace.builder import Registry
    from mace.builder.kinds import funnel as FK, screen as SK
    return Registry(FK.KINDS + SK.KINDS + FAKE_KINDS)


def make_job(root, p, name=None):
    """An enumeration job folder of the periodicity ``p`` set (``"mixed"``: three cells and two molecules)."""
    pytest.importorskip("ase")                       # the candidate files are written and read with ASE
    from mace.builder import jobs
    reg = registry()
    out = Path(root) / (name or f"job{p}")
    kid = "fakefunnel.mixed" if p == "mixed" else f"fakefunnel.c{p}d"
    res = jobs.run(reg.get(kid), out=out, registry=reg)
    assert res["status"] == "done" and res["count"] == 5, res
    return out


def _stub_method(fingerprint=None):
    from mace.core.methods import MethodDescriptor
    desc = MethodDescriptor("mlip", "stub-lj", reference=("MPtrj",), source="tests")
    return {"model": "stub-lj", "label": STUB_LABEL, "tier": 1, "rung": "GGA", "reference": STUB_REF,
            "descriptor": desc.to_dict(), "fingerprint": fingerprint or desc.fingerprint(), "device": "cpu",
            "device_setting": "none", "step": "OPT", "info": {}, "license": {}}


def _moved(structure, by=(0.01, 0.02, 0.03)):
    """The 'MLIP-relaxed' geometry of the fake run: every atom moved by ``by`` (Å)."""
    pos = tuple(tuple(float(x) + d for x, d in zip(p, by)) for p in structure.positions)
    return dataclasses.replace(structure, positions=pos)


def fake_mlip(job, *, fingerprints=None, step="OPT"):
    """A fake ``screen.mlip`` run on every candidate of ``job`` in PB-D1's format (module doc of
    ``mace.builder.screen``): the test's numbers, the stub model's method, the relaxed files. Returns its index."""
    from mace.builder import jobs, screen as S
    from mace.builder.cli import read_structure
    from mace.builder.store import _structure_bytes
    lines = list(jobs._index_lines(job))
    index = Path(job) / jobs.INDEX_FILE
    inp = {"path": str(index), "sha256": S._sha(index), "screen": None}
    params = {"screen.model": "stub-lj", "screen.step": step, "screen.relax_cell": False, "screen.fmax": None,
              "screen.steps": None}
    folder = S.run_folder(job, "screen.mlip", params, inp["sha256"])
    method = dict(_stub_method(), step=step)
    out = []
    for k, x in enumerate(lines):
        rel = None
        if step == "OPT":
            data, ext, _ = _structure_bytes(_moved(read_structure(Path(job) / x["file"])))
            (folder / S.RELAXED).mkdir(parents=True, exist_ok=True)
            (folder / S.RELAXED / f"{x['token']}{ext}").write_bytes(data)
            rel = f"{folder.name}/{S.RELAXED}/{x['token']}{ext}"
        out.append(dict(x, survived=True, status="screened", mlip_energy_per_atom=ENERGY[k],
                        mlip_volume_change=None if int(x["periodicity"]) == 0 else DV[k], mlip_max_force=FMAX[k],
                        method_fingerprint=(fingerprints or {}).get(k, method["fingerprint"]), steps=10,
                        converged=True, relaxed=rel))
    for k, r in S._ranked(out, "mlip_energy_per_atom").items():
        out[k]["mlip_rank"] = r
    S._write_run(folder, "screen.mlip", inp, params, out, {"method": method, "provenance": None})
    return folder / S.INDEX_FILE


def ranked(index, top_k=5, by="mlip_energy_per_atom"):
    """The real ``screen.rank`` on a screen index; returns the ranked index."""
    reg = registry()
    built = reg.run(reg.get("screen.rank"), values={"rank.screen": {"path": str(index)}, "rank.top_k": top_k,
                                                     "rank.by": by})
    return Path(built.report["index"])


def screened(root, p, name=None, **kw):
    """(job folder, the MLIP index, the ranked index) of the periodicity ``p`` set."""
    job = make_job(root, p, name)
    mlip = fake_mlip(job, **kw)
    return job, mlip, ranked(mlip)


def funnel(index, **values):
    reg = registry()
    return reg.run(reg.get("funnel.to_workflow"), values={"funnel.screen": {"path": str(index)}, **values})


def _lines(index):
    return [json.loads(x) for x in Path(index).read_text(encoding="utf-8").splitlines() if x]


def expected_order(p, key="mlip_energy_per_atom"):
    """The test's own ranking (V2): candidate positions, lowest first (the volume change by its size)."""
    vals = {"mlip_energy_per_atom": ENERGY, "mlip_volume_change": DV, "mlip_max_force": FMAX}[key]
    return sorted(range(5), key=lambda k: (abs(vals[k]) if key == "mlip_volume_change" else vals[k], k))


def same_atoms(cif, ref, tol=1e-6):
    """The CIF read back with ASE (its symmetry expanded) holds the atoms of ``ref`` (an ASE Atoms) in the same cell,
    each within ``tol`` Å (by fractional coordinates, nearest image)."""
    import ase.io
    import numpy as np
    back = ase.io.read(str(cif), format="cif")
    assert len(back) == len(ref), (cif, len(back), len(ref))
    assert np.abs(back.cell.cellpar() - ref.cell.cellpar()).max() < 1e-5
    cell = ref.cell.array
    fa, fb = ref.get_scaled_positions(wrap=False), back.get_scaled_positions(wrap=False)
    used = set()
    for i in range(len(back)):
        d = fa - fb[i]
        d -= np.round(d)
        dist = np.linalg.norm(d @ cell, axis=1)
        for j in used:
            dist[j] = np.inf
        dist[ref.numbers != back.numbers[i]] = np.inf
        j = int(np.argmin(dist))
        assert dist[j] <= tol, (cif, i, float(dist[j]))
        used.add(j)


def _read(path, periodicity):
    import ase.io
    atoms = ase.io.read(str(path))
    if periodicity == 3:
        atoms.pbc = True
    return atoms


# --- (A) 1: declarations -------------------------------------------------------------------------------------------

def test_kinds_module_imports_alone():
    code = ("import sys; import importlib, mace.builder; before = set(sys.modules); "
            "K = importlib.import_module('mace.builder.kinds.funnel'); "
            "bad = sorted(m for m in set(sys.modules) - before if m.split('.')[0] in ('ase', 'spglib', 'numpy') "
            "or m.startswith(('mace.preopt', 'mace.workflow', 'mace.codes', 'mace.builder.funnel', "
            "'mace.builder.screen'))); print(len(K.KINDS), bad)")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"}, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "1 []"


def test_declarations():
    from mace import builder
    from mace.builder import funnel as F
    from mace.builder.kinds import funnel as FK
    (k,) = FK.KINDS
    assert (k.id, k.title, k.fn, k.group, k.accepts, k.produces, k.pool, k.replay) == (
        "funnel.to_workflow", "Send top candidates to a workflow", "mace.builder.funnel:to_workflow", "screen", (), (),
        True, "exact")
    assert (k.placement.category, k.placement.order, k.placement.when, k.placement.menu_title) == (
        "Build: Screen", 50, "always", "Send Top Candidates to a Workflow…")
    keys = {s.key: s for s in k.params}
    assert list(keys) == ["funnel.screen", "funnel.top_k", "funnel.geometry", "funnel.template"]
    assert (keys["funnel.screen"].type, keys["funnel.screen"].required, keys["funnel.screen"].default) == (
        "file", True, None)
    top = keys["funnel.top_k"]
    assert (top.type, top.default, top.constraints.min, top.constraints.max) == ("int", 10, 1, 10000)
    assert (keys["funnel.geometry"].choices, keys["funnel.geometry"].default) == (("built", "relaxed"), "built")
    # every optional key has a default: no BUILDER_NOT_SET row is needed
    assert all(s.default is not None for s in k.params if not s.required)
    assert F.R_FUN_1 == "top_k {k} is larger than the {n} ranked candidates"
    assert F.check_top_k(9, 5) == "top_k 9 is larger than the 5 ranked candidates" and F.check_top_k(5, 5) is None
    # BK109: the Screen panel once its module exists
    assert builder.panel_for(k) == "builder_screen"
    assert "funnel.to_workflow" in {x.id for x in builder.default_registry().kinds()}


def test_templates_are_the_workflows_and_the_default_is_its_own():
    """The kind's template list is mace workflow's table (the planner's menu order first) and its default is the
    template mace workflow and New Workflow start on, read from the planner, the argparse default and the dialog."""
    import re
    from mace.builder import funnel as F
    from mace.builder.kinds import funnel as FK
    from mace.workflow.common.constants import PLANNER_TEMPLATE_MENU, WORKFLOW_TEMPLATES, planner_template_numbers
    spec = {s.key: s for s in FK.KINDS[0].params}["funnel.template"]
    menu = list(PLANNER_TEMPLATE_MENU) + [t for t in WORKFLOW_TEMPLATES if t not in PLANNER_TEMPLATE_MENU]
    assert list(spec.choices) == menu
    assert list(spec.choice_labels) == [f"{' → '.join(WORKFLOW_TEMPLATES[t])} ({t})" for t in menu]
    planner = (REPO_ROOT / "mace" / "workflow" / "planner.py").read_text(encoding="utf-8")
    number = re.search(r'"Select workflow template", template_options, "(\d+)"', planner).group(1)
    by_number = {str(v): k for k, v in planner_template_numbers().items()}
    assert by_number[number] == spec.default == F.DEFAULT_TEMPLATE
    cli = (REPO_ROOT / "mace" / "run_mace.py").read_text(encoding="utf-8")
    assert re.search(r'"--workflow", "-w", default="(\w+)"', cli).group(1) == spec.default
    dialog = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "workflow_dialog.js").read_text(encoding="utf-8")
    assert f'template: "{spec.default}"' in dialog


def _cli(root, *args, **extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DOS_TEMPERATURE_K")}
    env.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg", **extra)
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(root), env=env,
                          capture_output=True, text=True, timeout=900)


def test_build_list_lists_the_kind(tmp_path):
    p = _cli(tmp_path, "build", "list", "--all")             # --all: also where ASE or spglib is missing
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "funnel.to_workflow" in p.stdout


# --- (A) 2: the folder ------------------------------------------------------------------------------------------------

def test_top_three_as_built(tmp_path):
    from mace.builder import funnel as F
    job, mlip, index = screened(tmp_path, 3)
    built = funnel(index, **{"funnel.top_k": 3})
    rep = built.report
    folder = Path(rep["folder"])
    assert folder.parent == index.parent and folder.name.startswith("workflow-") and len(folder.name) == 17
    lines = {x["i"]: x for x in _lines(job / "index.jsonl")}
    want = [lines[k]["token"] for k in expected_order(3)[:3]]
    assert [r["token"] for r in rep["inputs"]] == want and [r["rank"] for r in rep["inputs"]] == [1, 2, 3]
    assert sorted(p.name for p in (folder / F.INPUTS).iterdir()) == sorted(f"{t}.cif" for t in want)
    for k in expected_order(3)[:3]:
        same_atoms(folder / F.INPUTS / f"{lines[k]['token']}.cif", _read(job / lines[k]["file"], 3))
    spec = json.loads((folder / F.SPEC_FILE).read_text())
    assert spec == {"version": 1, "label": f"{index.parent.name}-top3",
                    "inputs": {"type": "cif", "directory": "inputs"}, "template": "full_electronic"}
    # the rock salt cell keeps its group; the others are written in theirs too (Pm-3m)
    assert {r["cif"]["mode"] for r in rep["inputs"]} == {"input_group"}
    readme = (folder / F.README_FILE).read_text()
    assert f"Model: {STUB_LABEL} · tier 1 · {STUB_REF}" in readme
    assert all(t in readme for t in want)
    assert rep["command"] == f"mace workflow --spec {folder / F.SPEC_FILE} --write-plan"
    # no method, tier or setting reaches the workflow input (BK72)
    for word in ("stub", "mlip", "tier", "functional", "basis", "resources", "method"):
        assert word not in (folder / F.SPEC_FILE).read_text().lower()
    # the same input gives the same files (nothing depends on the clock)
    before = {p.name: p.read_bytes() for p in (folder / F.INPUTS).iterdir()}
    again = funnel(index, **{"funnel.top_k": 3})
    assert again.report["folder"] == rep["folder"]
    assert {p.name: p.read_bytes() for p in (folder / F.INPUTS).iterdir()} == before


def test_relaxed_geometry(tmp_path):
    from mace.builder import funnel as F
    job, mlip, index = screened(tmp_path, 3)
    rep = funnel(index, **{"funnel.top_k": 2, "funnel.geometry": "relaxed"}).report
    folder = Path(rep["folder"])
    lines = {x["token"]: x for x in _lines(mlip)}
    for r in rep["inputs"]:
        same_atoms(folder / F.INPUTS / f"{r['token']}.cif", _read(job / lines[r["token"]]["relaxed"], 3))
        assert r["source"] == lines[r["token"]]["relaxed"]
    assert "MLIP-relaxed" in (folder / F.README_FILE).read_text()
    assert funnel(index, **{"funnel.top_k": 2}).report["folder"] != rep["folder"]     # its own recipe


def test_refusals(tmp_path):
    from mace.builder import funnel as F
    from mace.core.refusal import RefusedError
    job, mlip, index = screened(tmp_path, 3)
    with pytest.raises(RefusedError) as e:
        funnel(index, **{"funnel.top_k": 9})
    assert [(r.reason, r.axis) for r in e.value.refusals] == [("top_k 9 is larger than the 5 ranked candidates",
                                                               "funnel.top_k")]
    for unranked in (mlip, job / "job.json"):
        with pytest.raises(RefusedError) as e:
            funnel(unranked, **{"funnel.top_k": 1})
        assert e.value.refusals[0].reason == F.NOT_RANKED.format(path=unranked)
        assert e.value.refusals[0].axis == "funnel.screen"
    sp_job = make_job(tmp_path, 3, "sp")
    sp = ranked(fake_mlip(sp_job, step="SP"))
    with pytest.raises(RefusedError) as e:
        funnel(sp, **{"funnel.top_k": 1, "funnel.geometry": "relaxed"})
    assert e.value.refusals[0].axis == "funnel.geometry"
    assert e.value.refusals[0].reason == F.NOT_RELAXED.format(token=_lines(sp)[expected_order(3)[0]]["token"])
    assert not list(index.parent.glob("workflow-*")), "a refused run writes nothing"


# --- (A) 3: one method --------------------------------------------------------------------------------------------------

def test_two_methods_are_never_sent_together(tmp_path):
    from mace.builder import screen as S
    from mace.core.refusal import RefusedError
    job, mlip, index = screened(tmp_path, 3)
    lines = _lines(index)
    lines[1]["method_fingerprint"] = "another-model"
    index.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines), encoding="utf-8")
    with pytest.raises(RefusedError) as e:
        funnel(index, **{"funnel.top_k": 2})
    assert e.value.refusals[0].reason == "energies from different methods are never compared: rank one method at a time"
    assert e.value.refusals[0].reason == S.MIXED_METHODS


# --- (A) 4: item 5 and the workflow's defaults -------------------------------------------------------------------------

MASKED = ("created", "workflow_id")


def write_plan(root, spec, work):
    """``mace workflow --spec SPEC --write-plan --json`` (the CLI); returns the plan."""
    p = _cli(root, "workflow", "--spec", str(spec), "--write-plan", "--json", "--work-dir", str(work))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return json.loads(Path(json.loads(p.stdout)["plan_file"]).read_text())


def _masked(plan):
    plan = {k: v for k, v in plan.items() if k not in MASKED}
    plan["spec"] = {k: v for k, v in plan["spec"].items() if k != "source"}
    return plan


def oracle(tmp_path, folder, template="full_electronic", steps=None):
    """The hand-written spec: the same CIFs (their folder, absolute), the same template and label, nothing else
    (``steps`` only for the dimensionality of a 2D, 1D or 0D set)."""
    spec = json.loads((folder / "workflow_spec.json").read_text())
    want = {"version": 1, "label": spec["label"], "inputs": {"type": "cif", "directory": str(folder / "inputs")},
            "template": template, **({"steps": steps} if steps else {})}
    path = tmp_path / "oracle" / "spec.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(want))
    return path


def test_the_plan_is_mace_workflows_own(tmp_path):
    pytest.importorskip("ase")
    job, mlip, index = screened(tmp_path, 3)
    folder = Path(funnel(index, **{"funnel.top_k": 3}).report["folder"])
    got = write_plan(tmp_path, folder / "workflow_spec.json", tmp_path / "w1")
    want = write_plan(tmp_path, oracle(tmp_path, folder), tmp_path / "w2")
    assert json.dumps(_masked(got), sort_keys=True) == json.dumps(_masked(want), sort_keys=True)
    first = got["cif_conversion_config"]
    assert first["is_spin_polarized"] is True and first["is_spin_polarized"] == want["cif_conversion_config"][
        "is_spin_polarized"]
    for key in ("method", "dft_functional", "use_dispersion", "basis_set", "basis_set_type", "dft_grid"):
        assert first.get(key) == want["cif_conversion_config"].get(key), key
    assert got["workflow_sequence"] == ["OPT", "SP", "BAND", "DOSS"]
    assert sorted(Path(f).name for f in got["input_files"]["cif"]) == sorted(p.name for p in (folder / "inputs").iterdir())


def test_execute_on_a_database_holding_screen_rows(tmp_path):
    """CRT-P4-B M8: the funnel's plan launched with ``mace workflow --execute`` (fake SLURM) on a database that
    holds the screen's rows (the pre-screen's ``on_finish``): no traceback, the first decks submitted."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from fake_slurm import FakeSlurm
    from test_array_default_path_golden import _env, _mace
    from mace.builder import screen as S
    from mace.database.materials import MaterialDatabase
    root = tmp_path / "wf"
    root.mkdir()
    job, mlip, index = screened(root, 3)
    db = root / "materials.db"
    MaterialDatabase(str(db), ase_db_path=str(root / "structures.db"))
    report = {"run": str(mlip.parent), "job": str(job), "index": str(mlip)}
    # a stand-in run record: no provenance and no Save survivors setting (``screen._saves``: a record without it saves)
    rec = type("Rec", (), {"provenance": (), "recipe_dict": lambda self: {}})()
    assert len(S.on_finish({"report": report}, rec, db=str(db), lock=None)["saved"]) == 5
    folder = Path(funnel(index, **{"funnel.top_k": 2}).report["folder"])
    fake = FakeSlurm(tmp_path)
    env = _env(tmp_path, fake)
    env.update(XDG_CACHE_HOME=str(tmp_path / "cache"), MACE_SITE_CONFIG="none")
    p = _mace(root, env, "workflow", "--spec", str(folder / "workflow_spec.json"), "--write-plan", "--json",
              "--work-dir", str(root))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    plan_file = Path(json.loads(p.stdout)["plan_file"])
    plan = json.loads(plan_file.read_text())
    plan["isolation_mode"] = "shared"                 # the engine reads the folder's materials.db with the screen rows
    plan_file.write_text(json.dumps(plan, indent=2))
    p = _mace(root, env, "workflow", "--execute", str(plan_file), stdin="y\n")
    assert p.returncode == 0 and "Traceback" not in p.stdout + p.stderr, p.stdout[-4000:] + p.stderr[-4000:]
    assert len(fake.calls("sbatch")) >= 1


# --- (A) 5: 2D, 1D and 0D -----------------------------------------------------------------------------------------------

DIM = {2: "SLAB", 1: "POLYMER", 0: "MOLECULE"}


def _convert(tmp_path, folder, plan, p):
    """The first decks as the workflow's executor writes them: NewCifToD12 in batch mode on the inputs folder with
    the plan's conversion settings."""
    cfg = tmp_path / f"cfg{p}.json"
    cfg.write_text(json.dumps(plan["cif_conversion_config"]))
    out = tmp_path / f"decks{p}"
    out.mkdir()
    r = subprocess.run([sys.executable, str(REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch", "--options_file",
                        str(cfg), "--cif_dir", str(folder / "inputs"), "--output_dir", str(out)],
                       capture_output=True, text=True, timeout=600, cwd=str(tmp_path),
                       env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return sorted(out.glob("*.d12"))


@pytest.mark.parametrize("p", (2, 1, 0))
def test_lower_periodicities(tmp_path, p):
    pytest.importorskip("spglib")
    from mace.builder import funnel as F
    from mace.core.refusal import RefusedError
    job, mlip, index = screened(tmp_path, p)
    values = {"funnel.top_k": 2}
    if p == 0:                                         # CRYSTAL runs no BAND or DOSS for a molecule
        with pytest.raises(RefusedError) as e:
            funnel(index, **values)
        r = e.value.refusals[0]
        assert r.axis == "funnel.template" and "BAND and DOSS" in r.reason and "full_electronic" in r.reason
        assert r.reason.endswith(": basic_opt, opt_sp, double_opt, charge_analysis, opt_sp_freq")
        values["funnel.template"] = "opt_sp"
    rep = funnel(index, **values).report
    folder = Path(rep["folder"])
    spec = json.loads((folder / F.SPEC_FILE).read_text())
    assert spec["steps"] == {"OPT_1": {"overrides": {"dimensionality": DIM[p]}}}
    assert set(spec) == {"version", "label", "inputs", "template", "steps"}
    lines = {x["token"]: x for x in _lines(job / "index.jsonl")}
    for r in rep["inputs"]:
        assert r["cif"]["mode"] == "p1" and r["periodicity"] == p
        same_atoms(folder / F.INPUTS / f"{r['token']}.cif", _read(job / lines[r["token"]]["file"], p))
    plan = write_plan(tmp_path, folder / F.SPEC_FILE, tmp_path / "w1")
    want = write_plan(tmp_path, oracle(tmp_path, folder, spec["template"], spec["steps"]), tmp_path / "w2")
    assert json.dumps(_masked(plan), sort_keys=True) == json.dumps(_masked(want), sort_keys=True)
    assert plan["cif_conversion_config"]["dimensionality"] == DIM[p]
    assert plan["cif_conversion_config"]["is_spin_polarized"] is True
    decks = _convert(tmp_path, folder, plan, p)
    assert len(decks) == 2
    for d in decks:
        text = d.read_text().splitlines()
        assert text[1].strip() == DIM[p], d.name


def test_mixed_periodicities_are_refused(tmp_path):
    from mace.builder import funnel as F
    from mace.core.refusal import RefusedError
    job = make_job(tmp_path, "mixed")
    index = ranked(fake_mlip(job))
    with pytest.raises(RefusedError) as e:
        funnel(index, **{"funnel.top_k": 5})
    assert e.value.refusals[0].reason == F.MIXED_PERIODICITY.format(k=5, dims="3D and 0D")
    # the top two (candidates 1 and 4 of the test's order) are a cell and a molecule; the top one alone is sent
    assert funnel(index, **{"funnel.top_k": 1}).report["count"] == 1


# --- (A) 6: the CLI and MCP routes write the same folder ----------------------------------------------------------------

def _tree(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "README.txt"}


def test_cli_and_mcp_write_the_same_folder(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import mcp
    from mace.mcp_server import plugins  # noqa: F401
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.registry import Registry, load_plugins
    from mace.mcp_server.server import Dispatcher
    a, b, c = (tmp_path / x for x in "abc")
    for root in (a, b, c):
        root.mkdir()
        screened(root, 3, "job")
    index_rel = Path(*ranked_rel(a))
    p = _cli(a, "build", "run", "funnel.to_workflow", "--funnel-screen", str(index_rel), "--funnel-top-k", "3",
             "--no-input")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    cli_rep = json.loads(p.stdout[p.stdout.index("\n{\n") + 1:])["report"]       # after the summary lines
    spec = next(s for s in mcp.plugin_specs() if s.name == "builder_run")
    d = Dispatcher(ServerConfig(root=b))
    reg = Registry()
    load_plugins(reg, [spec])
    d.registry = reg
    out = d.call_tool("builder_run", {"kind": "funnel.to_workflow", "settings": {"funnel_screen": {"path": str(index_rel)},
                                                                                 "funnel_top_k": 3}})
    assert not out["isError"], out
    mcp_rep = out["structuredContent"]["report"]
    py_rep = funnel(c / index_rel, **{"funnel.top_k": 3}).report
    names = {Path(r["folder"]).name for r in (cli_rep, mcp_rep, py_rep)}
    assert len(names) == 1, names
    name = names.pop()
    trees = [_tree(root / index_rel.parent / name) for root in (a, b, c)]
    assert trees[0] == trees[1] == trees[2] and len(trees[0]) == 4      # the spec and three CIFs


def ranked_rel(root):
    """The ranked index of ``root/job`` relative to ``root`` (the one ``screen-*`` folder holding a rank run)."""
    for run in sorted((Path(root) / "job").glob("screen-*")):
        if json.loads((run / "screen.json").read_text())["kind"] == "screen.rank":
            return ("job", run.name, "index.jsonl")
    raise AssertionError("no rank run")
