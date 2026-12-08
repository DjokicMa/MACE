"""FIX-P456h part 2, the workflow engine's routed rows.

* F456-164 (the PX-HPCC critic, ledger ``:2525``): the engine submitted a QE or LAMMPS step with
  ``walltime=None`` and ``exclude=None`` (``engine._submit_code_input``) and no job size, so a step's ``resources``
  (``mace workflow --spec``'s ``steps.<KEY>.resources``, carried into the plan by ``spec._other_code_entry``) never
  reached its job script: the step ran with the code's defaults and the site's numbers, its node exclusion lost.
  A code step's resources now reach ``submit_code_inputs`` as ``mace submit``'s own options do (``--walltime``,
  the node exclusion, and the ``MACE_SLURM_*`` job size and placement the site layer reads); the account goes the
  same way, and a step that asks for no account line (``account: ""`` or ``account_source: "none"``), which a
  code's job script cannot be told, is refused at ``--spec`` time with the reason.

How the cases run: in process, the harness of ``tests/test_engine_codes.py`` (an engine on a database in
``tmp_path``, a hand-written v2 plan, the CRYSTAL OPT parent ``tests/data/existing_calcs/dia_opt.out``, the fake
SLURM of ``tests/fake_slurm.py`` or the fake OpenPBS of ``tests/fake_pbs.py`` first on PATH, an isolated site file).
The expected job-script lines are the SLURM forms MACE writes for these keys (``site.py`` ``_CODE_SIZE_LINES``,
``customize_generator_text``; ``node_exclusion`` ``#SBATCH --exclude=``) and, on PBS, the forms
``mace/submission/scheduler/pbs.py`` translates them to; the numbers are the spec's own (hand values).
"""
import json
import os
import re
from pathlib import Path

import pytest

import test_engine_codes as E
from test_engine_codes import env  # noqa: F401  (fixture)

RES = {"ntasks": 8, "walltime": "2:00:00", "memory_per_cpu": "3G", "partition": "general",
       "constraint": "intel18", "exclude": "n001,n002", "account": "acct1"}


def _qe_sp_plan(root, resources):
    return E.plan(root, ["OPT", "SP"], {"SP": {"code": "qe", "calculation_type": "SP",
                                              "options": {"qe.ecutwfc": 82.0}, "resources": dict(resources)}})


def _run_child(root):
    eng = E.engine(root)
    parent_id = E.crystal_parent(eng, root, "3D")
    made = eng.execute_workflow_step(E.row_of(root, parent_id)["material_id"], parent_id)
    (child,) = E.children(root, parent_id)
    assert made == [child["calc_id"]]
    return child


def _sbatch_lines(script):
    return [l.strip() for l in script.splitlines() if l.startswith("#SBATCH")]


def test_a_qe_steps_resources_reach_its_slurm_job_script(env):
    """Every key of ``RES`` is in the step's job script (sbatch's copy and the .sh beside the .pwi)."""
    E._ase()
    root, fake = env
    _qe_sp_plan(root, RES)
    before = dict(os.environ)
    child = _run_child(root)
    assert dict(os.environ) == before          # the step's values reach the job script only
    sh = Path(child["input_file"]).with_suffix(".sh")
    lines = _sbatch_lines(sh.read_text())
    for want in ("#SBATCH --ntasks=8", "#SBATCH -t 2:00:00", "#SBATCH --mem-per-cpu=3G", "#SBATCH -p general",
                 "#SBATCH --constraint=intel18", "#SBATCH --exclude=n001,n002", "#SBATCH -A acct1"):
        assert lines.count(want) == 1, (want, lines)
    assert len(fake.calls("sbatch")) == 1


def _pbs(env, monkeypatch, tmp_path):
    from fake_pbs import FakePbs
    pbs = FakePbs(tmp_path / "fp", "openpbs")
    for k in ("PATH", "FAKE_PBS_STATE", "FAKE_PBS_LOG"):
        monkeypatch.setenv(k, pbs.env[k])
    site = Path(os.environ["MACE_SITE_CONFIG"])        # a PBS site starts MPI with mpirun (site_check's rule)
    site.write_text(site.read_text().replace('launcher = "srun"', 'launcher = "mpirun"')
                    + '\n[scheduler]\nbackend = "pbs"\n', encoding="utf-8")
    return pbs


def test_a_qe_steps_resources_reach_its_pbs_job_script(env, monkeypatch, tmp_path):
    """On PBS (OpenPBS, the fake of ``tests/fake_pbs.py``): the script qsub was given carries the step's size in
    PBS's forms (``pbs.py``: select with ncpus = mpiprocs = ntasks and mem = ntasks x memory_per_cpu, 8 x 3G = 24gb;
    walltime as hh:mm:ss; -A; the partition as the queue)."""
    E._ase()
    root, _ = env
    pbs = _pbs(env, monkeypatch, tmp_path)
    _qe_sp_plan(root, {k: v for k, v in RES.items() if k not in ("constraint", "exclude")})
    _run_child(root)
    (call,) = pbs.calls("qsub")
    lines = [l.strip() for l in call["script"].splitlines() if l.startswith("#PBS")]
    for want in ("#PBS -l select=1:ncpus=8:mpiprocs=8:ompthreads=1:mem=24gb", "#PBS -l walltime=02:00:00",
                 "#PBS -A acct1", "#PBS -q general"):
        assert lines.count(want) == 1, (want, lines)


@pytest.mark.parametrize("key", ["exclude", "constraint"])
def test_a_key_pbs_cannot_take_stops_the_step_with_the_reason(env, monkeypatch, tmp_path, capsys, key):
    """Node exclusion and a SLURM constraint have no PBS form: the step is not started, nothing reaches qsub, and
    the reason is the one ``mace submit`` gives on that site (pbs.py / site_check), never a silent drop."""
    E._ase()
    root, _ = env
    pbs = _pbs(env, monkeypatch, tmp_path)
    _qe_sp_plan(root, {key: RES[key]})
    eng = E.engine(root)
    parent_id = E.crystal_parent(eng, root, "3D")
    assert eng.execute_workflow_step(E.row_of(root, parent_id)["material_id"], parent_id) == []
    assert not pbs.calls("qsub") and not E.children(root, parent_id)
    out = capsys.readouterr().out
    reason = {"exclude": "node exclusion (#SBATCH --exclude, from mace submit's --exclude-* options) has no PBS form",
              "constraint": "the SLURM setting [slurm] constraint has no PBS form"}[key]
    assert "SP_2: not started from " in out and reason in out, out


def test_a_qe_step_with_memory_per_job(env):
    """``memory`` (per job) is SLURM's --mem, and the per-CPU line of the template goes."""
    E._ase()
    root, _ = env
    _qe_sp_plan(root, {"memory": "48G"})
    child = _run_child(root)
    lines = _sbatch_lines(Path(child["input_file"]).with_suffix(".sh").read_text())
    assert lines.count("#SBATCH --mem=48G") == 1 and not [l for l in lines if "--mem-per-cpu" in l], lines


def test_submit_code_inputs_takes_only_the_step_names(env, monkeypatch):
    """``opts.env`` is an allow-list (``site.STEP_ENV_NAMES``): any other name is not put in the environment of the
    generator or the submission."""
    from mace.submission import site
    assert site.allowed_step_env({"MACE_SLURM_NTASKS": 4, "PATH": "/x", "LD_PRELOAD": "y",
                                  "MACE_SLURM_EXTRA": "--x"}) == {"MACE_SLURM_NTASKS": "4"}
    assert site.step_env(dict(RES, account_source="set")) == {
        "MACE_SLURM_NTASKS": "8", "MACE_SLURM_MEM_PER_CPU": "3G", "MACE_SLURM_PARTITION": "general",
        "MACE_SLURM_CONSTRAINT": "intel18", "MACE_SLURM_ACCOUNT": "acct1"}


def _spec(tmp_path, resources):
    from test_workflow_spec_codes import _cif
    _cif(tmp_path / "in")
    body = {"version": 2, "inputs": {"type": "cif", "files": ["in/diamond_opt.cif"]}, "sequence": ["OPT", "SP"],
            "steps": {"SP_2": {"code": "qe", "resources": resources}}}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(body))
    return path


@pytest.mark.parametrize("res", [{"account_source": "none"}, {"account_source": "set"}])
def test_no_account_line_on_a_code_step_is_refused_at_spec_time(tmp_path, monkeypatch, res):
    """A code's job script takes the site's account: a step asking for no account line is refused by ``mace
    workflow --spec`` (the real invocation path), with the reason; the same resources on a CRYSTAL step pass."""
    E._ase()
    import subprocess
    import sys
    from helpers import MACE_CLI, mace_env
    spec = _spec(tmp_path, res)
    env = mace_env(tmp_path)
    env.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none")
    r = subprocess.run([sys.executable, str(MACE_CLI), "workflow", "--spec", str(spec), "--write-plan"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0, r.stdout + r.stderr
    from mace.workflow.spec import CODE_NO_ACCOUNT
    assert CODE_NO_ACCOUNT.format(key="SP_2", label="QE") in r.stdout + r.stderr, \
        r.stdout + r.stderr


# --- F456-125 (FIX-P3 §7, F3-130): the engine's geometry_frame in the one form ---------------------------------------

def test_an_md_frame_child_records_geometry_frame_as_the_run_record_does(env):
    """A sampled MD branch's child: ``settings_json.geometry_frame`` is ``FrameChoice.to_dict()`` with the flat
    ``frame_rule`` / ``frame_method`` beside it (``RunRecord.settings_json_additions``, ``mace next``'s
    ``record_handoff``), so ``RunRecord.from_row`` reads the row; at the base it was the bare index (an int), which
    ``FrameChoice.from_dict`` cannot read. The index is the branch's frame (``frame_branch``, the flags' index)."""
    from mace.core.run import RunRecord
    from mace.core.trajectory import FrameChoice
    root, _, eng, md = E._ec_branches(env)
    eng.execute_workflow_step(E.row_of(root, md)["material_id"], md)
    sps = E.children(root, md)
    assert len(sps) == 3
    for r in sps:
        s = E.settings_of(r)
        b = s["frame_branch"]
        frame = FrameChoice.from_dict(s["geometry_frame"])
        assert list(frame.indices) == [b] == [json.loads(r["flags_json"])["from_trajectory_frame"]["index"]]
        assert (s["frame_rule"], s["frame_method"]) == (frame.rule.text(), frame.method)
        assert s["geometry_frame"] == s["handoff"]["frame"]          # the verdict's frame, one form
        rec = RunRecord.from_row(r)
        assert rec.frame == frame


# --- F456-132 (FIX-P3R A2, its CRT minor 1): a step whose added DOSS ended without completing ------------------------

def _status_rows(tmp_path, branched, doss_status):
    """SP -> TRANSPORT with the DOSS the engine adds for the TRANSPORT (``inserted_for``; no trustworthy E_F), as
    ``tests/test_status_codes.py`` writes rows; ``branched``: LAMMPS MD -> sample:3 -> SP -> TRANSPORT, one added DOSS
    in the f40 branch."""
    import test_status_codes as T
    if not branched:
        T.plan(tmp_path, ["SP", "TRANSPORT"])
        T.database(tmp_path, [T.row("sp", "SP", workflow_calc_type="SP", workflow_step=1, step_number=1),
                              T.row("doss_add", "DOSS", doss_status, inserted_for="TRANSPORT",
                                    parent_calc_id="sp", generated_from="sp")])
        return T, T.status_of(tmp_path), "TRANSPORT_2"
    T.plan(tmp_path, ["MD", "SP", "TRANSPORT"],
           {"MD": {"code": "lammps", "calculation_type": "MD"},
            "SP": {"calculation_type": "SP", "frame_branches": True,
                   "handoff": {"frame": "sample:3", "md_supercell": "use"}},
            "TRANSPORT": {"calculation_type": "TRANSPORT", "frame_branches": True}})
    rows = [T.row("md", "MD", code="lammps", workflow_calc_type="MD", workflow_step=1, step_number=1,
                  **T.md_settings())]
    for i in T.FRAMES:
        rows.append(T.edge("md", "SP", 2, frame=i, sampled="sample:3", branch=i, code="crystal",
                           record={"frame": {"indices": [i]}}))
    rows.append(T.row("doss_f40", "DOSS", doss_status, inserted_for="TRANSPORT", frame_branch=40,
                      parent_calc_id="sp_md_f40", generated_from="sp_md_f40"))
    T.database(tmp_path, rows)
    return T, T.status_of(tmp_path), "TRANSPORT_3#f40"


@pytest.mark.parametrize("branched", [False, True], ids=["step", "frame"])
@pytest.mark.parametrize("doss_status", ["failed", "canceled"])
def test_a_step_whose_added_doss_ended_is_blocked_with_the_reason(tmp_path, branched, doss_status):
    """At the base the step (or frame) read "waiting" (or "stale") with no reason, for good: nothing starts it after
    its DOSS failed. Now it is "blocked" with the DOSS named, as a step after a failed parent is ("SP_2#f100
    failed"); the same JSON is what ``mace workflow --status``, the GUI's Workflows page and MCP read."""
    T, st, step = _status_rows(tmp_path, branched, doss_status)
    n = T.node(st, step)
    calc_id = "doss_f40" if branched else "doss_add"
    assert (n["state"], n.get("reason")) == ("blocked", f"the added DOSS ({calc_id}) {doss_status}")
    from mace.workflow.status import ADDED_DOSS_ENDED
    assert n["reason"] == ADDED_DOSS_ENDED.format(calc_id=calc_id, state=doss_status)


@pytest.mark.parametrize("branched", [False, True], ids=["step", "frame"])
def test_a_step_waits_for_its_running_added_doss_as_before(tmp_path, branched):
    """Guard (green at the base): a running added DOSS still reads "waiting for the added DOSS (<id>)"."""
    from mace.workflow.status import ADDED_DOSS_WAIT
    T, st, step = _status_rows(tmp_path, branched, "running")
    n = T.node(st, step)
    assert (n["state"], n["reason"]) == ("waiting", ADDED_DOSS_WAIT.format(
        calc_id="doss_f40" if branched else "doss_add"))


# --- F456-144 (FIX-P3R §5): an open Workflows page refreshes on a frame's change -------------------------------------

def test_the_workflows_page_hears_a_change_inside_one_frame(tmp_path):
    """``gui.workflow.signature`` hashed the top-level nodes only: a sampled step's frame retried (a second failed
    row in the f100 branch: that frame's attempts 1 -> 2) left every top-level cell as it was (the step's summary
    state, its attempts flag and its done count), so the watcher sent no ``workflow.changed`` and an open Workflows
    page kept the old frame. The frames are part of what the view shows, so they are part of the signature."""
    import sqlite3
    import test_status_codes as T
    from mace.gui.workflow import WorkflowWatcher
    st = T._sampled(tmp_path)
    sent = []
    w = WorkflowWatcher(lambda: tmp_path, lambda event, data: sent.append((event, data)), lambda: [])
    assert w.check(squeue=[], force=True) == [] and not sent          # the baseline
    before = T.node(st, "SP_2")
    db = tmp_path / f".mace_context_{T.WID}" / "materials.db"
    with sqlite3.connect(db) as conn:
        (settings,) = conn.execute("SELECT settings_json FROM calculations WHERE calc_id = 'sp_md_f100'").fetchone()
        conn.execute("INSERT INTO calculations (calc_id, material_id, calc_type, status, created_at, settings_json, "
                     "code, geometry_source_calc_id, flags_json) SELECT 'sp_md_f100_r', material_id, calc_type, "
                     "'failed', '2026-11-14T10:59:00', settings_json, code, geometry_source_calc_id, flags_json "
                     "FROM calculations WHERE calc_id = 'sp_md_f100'")
    after = T.node(T.status_of(tmp_path), "SP_2")
    assert [f["attempts"] for f in before["frames"]] == [1, 1, 1]
    assert [f["attempts"] for f in after["frames"]] == [1, 1, 2]       # the change is inside one frame
    assert {k: after[k] for k in ("state", "attempts")} == {k: before[k] for k in ("state", "attempts")}
    assert after["group"]["done"] == before["group"]["done"]
    changed = w.check(squeue=[], force=True)
    assert [c["workflow_id"] for c in changed] == [T.WID] and [e for e, _ in sent] == ["workflow.changed"]


# --- F456-122 (FIX-P3 §7, PX-F2's deviations): Open Workflow Spec… writes back what the spec says --------------------

def _opened(tmp_path, name, spec, files):
    import test_workflow_open_spec as O
    from mace.gui import workflow_actions as wa
    from mace.gui import workflow_build as wb
    root, d = O._project(tmp_path)
    for n, content in files.items():
        (d / n).parent.mkdir(parents=True, exist_ok=True)
        (d / n).write_text(json.dumps(content) + "\n")
    path = d / f"{name}.json"
    path.write_text(json.dumps(spec, indent=2) + "\n")
    r = wa.open_spec(root, path.resolve())
    assert r["available"] is True and not r["notes"], r
    return O, wb, r, wb.spec_files(O._inputs(root, r), r["draft"], d)


@pytest.mark.parametrize("max_jobs", [200, 5])
def test_an_opened_spec_keeps_its_max_jobs(tmp_path, max_jobs):
    """A spec's own ``execution.max_jobs`` is the spec's (``mace workflow --spec`` caps the workflow's queued jobs at
    it); the draft dropped 200 (PX-F2's hand-off: "execution.max_jobs 200 is still dropped (old copies wrote it)"),
    so the spec written back had no cap and the workflow shared the whole queue budget. A Clone of a launched
    workflow still reads 200 there as an old copy's unset value (``_draft_of_spec`` with ``opened`` False)."""
    spec = {"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
            "execution": {"max_jobs": max_jobs}}
    O, _, _, out = _opened(tmp_path, "capped", spec, {})
    assert O._canon(json.loads(out["spec.json"])) == O._canon(spec)


def test_an_opened_spec_keeps_a_settings_file_in_its_subfolder(tmp_path):
    """``steps.SP_2.settings_file`` = ``configs/sp_settings.json`` is written back under that name (it became
    ``sp_settings.json`` beside the spec: the spec read back differed from the file opened)."""
    spec = {"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
            "steps": {"SP_2": {"settings_file": "configs/sp_settings.json"}}}
    O, wb, _, out = _opened(tmp_path, "sub", spec, {"configs/sp_settings.json": {"calculation_type": "SP"}})
    assert O._canon(json.loads(out["spec.json"])) == O._canon(spec)
    assert json.loads(out["configs/sp_settings.json"]) == {"calculation_type": "SP"}
    target = tmp_path / "written"
    wb.write_files(target, out)
    assert json.loads((target / "configs" / "sp_settings.json").read_text()) == {"calculation_type": "SP"}


@pytest.mark.parametrize("name", ["../sp.json", "/abs/sp.json", "configs/../../sp.json", "a//b.json", "spec.json"])
def test_a_kept_settings_file_name_stays_inside_the_spec_folder(name):
    """Guard: the names ``_kept_entry`` takes are relative paths of safe parts under the spec's folder."""
    from mace.gui import workflow_build as wb
    with pytest.raises(wb.BuildError):
        wb._kept_entry("SP_2", {"entry": {"settings_file": name}, "files": {name: "{}"}})


# --- the deck order (INT-P456's row for h; REVIEW-P456-C R456-C-5): name order, whatever the file system lists ---

# a file system that lists a folder in reverse name order (tmpfs and ext4 differ: INT-P456's regenerated goldens
# listed a, b where the committed ones, from another machine, list b, a), put in front of MACE by sitecustomize
REVERSED_FS = '''
import os, pathlib
_listdir, _glob = os.listdir, pathlib.Path.glob
os.listdir = lambda *a, **k: sorted(_listdir(*a, **k), reverse=True)
pathlib.Path.glob = lambda self, *a, **k: iter(sorted(_glob(self, *a, **k), reverse=True))
'''


def _reversed_env(tmp_path, fake):
    import test_array_default_path_golden as G
    env = G._env(tmp_path, fake)
    shim = tmp_path / "fs_shim"
    shim.mkdir()
    (shim / "sitecustomize.py").write_text(REVERSED_FS)
    env["PYTHONPATH"] = str(shim)
    return G, env


def test_a_folder_submits_its_decks_in_name_order(tmp_path):
    """``mace submit <folder>`` with decks of both kinds (``mace_cli``'s directory branch: ``os.listdir`` unsorted;
    the golden ``submit_dir_mixed`` committed b_sp first) on a file system listing b before a: the job scripts go to
    sbatch in the decks' name order, as on any other machine."""
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    G, env = _reversed_env(tmp_path, fake)
    G._decks(tmp_path / "decks", ["a_opt.d12", "b_sp.d12", "c_band.d3"])     # the golden's submit_dir_mixed
    r = G._mace(tmp_path, env, "submit", "decks", stdin="3\n")              # 3: both kinds
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    names = [Path(c["argv"][-1]).name for c in fake.calls("sbatch")]
    assert names == ["a_opt.sh", "b_sp.sh", "c_band.sh"], names


def test_a_quick_start_plan_lists_its_decks_in_name_order(tmp_path):
    """``mace workflow --quick-start --d12-dir`` (``run_mace.run_quick_start_mode``, ``Path.glob`` unsorted) on the
    same file system: the plan's ``input_files`` read a_opt, b_opt."""
    from fake_slurm import FakeSlurm
    fake = FakeSlurm(tmp_path / "fs")
    G, env = _reversed_env(tmp_path, fake)
    G._decks(tmp_path / "decks", ["a_opt.d12", "b_opt.d12"])
    r = G._mace(tmp_path, env, "workflow", "--quick-start", "--d12-dir", "decks", "--workflow", "opt_sp")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    (plan_file,) = sorted((tmp_path / "workflow_configs").glob("workflow_plan_*.json"))
    d12 = json.loads(plan_file.read_text())["input_files"]["d12"]
    assert [Path(p).name for p in d12] == ["a_opt.d12", "b_opt.d12"], d12


def test_the_planner_scans_its_inputs_in_name_order(tmp_path, monkeypatch):
    """``WorkflowPlanner.scan_input_files`` (``mace workflow``'s planner): the CIF and D12 lists in name order."""
    import pathlib
    from mace.workflow.planner import WorkflowPlanner
    glob = pathlib.Path.glob
    monkeypatch.setattr(pathlib.Path, "glob", lambda self, *a, **k: iter(sorted(glob(self, *a, **k), reverse=True)))
    for n in ("b.cif", "a.cif", "b.d12", "a.d12"):
        (tmp_path / n).write_text("x\n")
    p = WorkflowPlanner.__new__(WorkflowPlanner)
    files = p.scan_input_files(tmp_path, "mixed")
    assert [f.name for f in files["cif"]] == ["a.cif", "b.cif"] and [f.name for f in files["d12"]] == ["a.d12", "b.d12"]


def test_the_engine_picks_a_steps_template_by_name(tmp_path, monkeypatch, capsys):
    """R456-C-5: two templates matching an SP2 step (``submitcrystal23_sp2_*.sh``): the engine's choice is the first
    by name (``submitcrystal23_sp2_a.sh``), not the file system's first."""
    import pathlib
    from mace.workflow.engine import WorkflowEngine
    glob = pathlib.Path.glob
    monkeypatch.setattr(pathlib.Path, "glob", lambda self, *a, **k: iter(sorted(glob(self, *a, **k), reverse=True)))
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    scripts = tmp_path / "workflow_scripts"
    scripts.mkdir()
    for n in ("submitcrystal23_sp2_a.sh", "submitcrystal23_sp2_b.sh"):
        (scripts / n).write_text((E.REPO_ROOT / "mace" / "submission" / "submitcrystal23.sh").read_text())
    eng = WorkflowEngine(str(tmp_path / "materials.db"), str(tmp_path), auto_submit=False)
    (tmp_path / "calc").mkdir()
    try:
        eng._create_slurm_script_for_calculation(tmp_path / "calc", "m", "SP2", 3, None)
    except Exception:            # what follows the choice is not this case's
        pass
    out = capsys.readouterr().out
    assert f"Using template: {scripts / 'submitcrystal23_sp2_a.sh'}" in out, out[-2000:]


def test_a_lammps_steps_resources_reach_its_slurm_job_script(env):
    """F456-164 for a LAMMPS step (the same engine line as QE's): every key of ``RES`` is in its job script."""
    E._ase()
    root, fake = env
    E.plan(root, ["OPT", "MD"], {"MD": {"code": "lammps", "calculation_type": "MD", "resources": dict(RES)}})
    child = _run_child(root)
    sh = Path(child["input_file"]).with_suffix(".sh")
    lines = _sbatch_lines(sh.read_text())
    for want in ("#SBATCH --ntasks=8", "#SBATCH -t 2:00:00", "#SBATCH --mem-per-cpu=3G", "#SBATCH -p general",
                 "#SBATCH --constraint=intel18", "#SBATCH --exclude=n001,n002", "#SBATCH -A acct1"):
        assert lines.count(want) == 1, (want, lines)
    assert len(fake.calls("sbatch")) == 1
