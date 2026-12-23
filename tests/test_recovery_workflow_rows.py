"""A recovered workflow row is submitted again with its step's own template and keeps its branch's name.

The queue manager's table of workflow templates (``_setup_script_paths``) names the templates of one plan only
(``submitcrystal23_opt_1.sh``, ``submitcrystal23_sp_2.sh``, ...). In a workflow whose first step is the SP the
folder holds ``submitcrystal23_sp_1.sh``: a recovered SP printed "Submit script not found: ...sp_2.sh", stayed
``failed`` and left a ``pending`` row with no settings behind. The template is now the step's own, as the
workflow executor names it (``submitcrystal23_<type>_<step>.sh``), from the workflow's own copy of its templates
or the folder's ``workflow_scripts/``.

The recovered deck of a sampled-frame branch's row was named ``<material>_<type>.d12``: two branches of one
material recovered at once shared a job name and its scratch folder. It keeps the branch's ``_f<i>`` now.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT, find_data

MACE_CLI = REPO_ROOT / "mace_cli"
WID = "workflow_20261204_000000_abcd"
SP = """TITLE
CRYSTAL
0 0 0
1
2.0
1
6 0.0 0.0 0.0
END
BASISSET
POB-TZVP-REV2
DFT
PBE
ENDDFT
TOLDEE
9
END
"""
MISSING = "Submit script not found"


def _template(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    source = "submit_prop.sh" if name.startswith("submit_prop") else "submitcrystal23.sh"
    shutil.copy(REPO_ROOT / "mace" / "submission" / source, folder / name)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A workflow folder whose first step is the SP (``workflow_scripts/`` holds ``submitcrystal23_sp_1.sh`` and
    ``submitcrystal23_opt_2.sh``), an sbatch that records its folder and script, and a queue manager in it."""
    from mace.queue.manager import EnhancedCrystalQueueManager

    root = tmp_path / "proj"
    for d in (root / "workflow_configs", root / "workflow_outputs" / WID):
        d.mkdir(parents=True)
    for name in ("submitcrystal23_sp_1.sh", "submitcrystal23_opt_2.sh"):
        _template(root / "workflow_scripts", name)
    cap = tmp_path / "sbatched"
    cap.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # each job its own id (the calculations table holds a job id once)
    (bin_dir / "sbatch").write_text(f'#!/bin/bash\necho "$PWD $1" >> "{cap}/calls"\n'
                                    f'echo "Submitted batch job $((4241 + $(wc -l < "{cap}/calls")))"\n')
    for tool, body in (("squeue", "exit 0"),
                       ("scontrol", "echo 'scontrol: error: Unable to contact slurm controller' >&2; exit 1")):
        (bin_dir / tool).write_text(f"#!/bin/bash\n{body}\n")
    for tool in ("sbatch", "squeue", "scontrol"):
        (bin_dir / tool).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    for k in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(root)
    mgr = EnhancedCrystalQueueManager(d12_dir=str(root), db_path=str(tmp_path / "mgr.db"),
                                      enable_tracking=True, enable_error_recovery=False)
    assert mgr.is_workflow_context and mgr.workflow_root == root
    mgr.db.create_material(material_id="NiO", formula="NiO", source_type="d12", source_file=str(root / "NiO.cif"))
    return root, mgr, cap


def _failed(mgr, root, folder, deck, calc_type="SP", step=1, **extra):
    """A failed workflow row in ``step_.../<folder>`` with its deck and the recovery deck a fix wrote beside it."""
    d = root / "workflow_outputs" / WID / folder
    d.mkdir(parents=True)
    (d / deck).write_text(SP)
    settings = {"workflow_id": WID, "workflow_step": step, "workflow_calc_type": calc_type, **extra}
    cid = mgr.db.create_calculation(material_id="NiO", calc_type=calc_type, input_file=str(d / deck),
                                    work_dir=str(d), settings=settings)
    mgr.db.update_calculation_status(cid, "failed", error_type="convergence_error")
    fixed = d / f"{Path(deck).stem}_recovery_20261204_000000.d12"
    fixed.write_text(SP.replace("TOLDEE\n9\n", "TOLDEE\n9\nMAXCYCLE\n800\n"))
    return mgr.db.get_calculation(cid), d, fixed


def _rows(mgr):
    with sqlite3.connect(mgr.db_path) as conn:
        conn.row_factory = sqlite3.Row
        return {r["calc_id"]: dict(r) for r in conn.execute("SELECT * FROM calculations")}


def _resubmitted(mgr, calc, fixed, capsys):
    """Resubmit ``calc`` with ``fixed``; (the printed lines, the parent's row, its one successor's row)."""
    ok = mgr.resubmit_fixed_calculation(calc, fixed_input=fixed)
    out = capsys.readouterr().out
    assert ok, out
    assert MISSING not in out
    rows = _rows(mgr)
    kids = [r for r in rows.values() if r["calc_id"] != calc["calc_id"] and r["material_id"] == "NiO"
            and json.loads(r["settings_json"] or "{}").get("workflow_step") == json.loads(
                calc["settings_json"])["workflow_step"]
            and r["work_dir"] == calc["work_dir"]]
    assert len(kids) == 1, rows
    return out, rows[calc["calc_id"]], kids[0]


def test_first_step_sp_is_resubmitted_with_its_steps_template(project, capsys):
    root, mgr, cap = project
    calc, d, fixed = _failed(mgr, root, "step_001_SP/NiO", "NiO.d12")
    out, parent, kid = _resubmitted(mgr, calc, fixed, capsys)
    assert "Running script generator: submitcrystal23_sp_1.sh" in out
    assert parent["status"] == "resubmitted"
    assert (kid["status"], Path(kid["input_file"]).name) == ("submitted", "NiO_sp.d12")
    assert json.loads(kid["settings_json"])["workflow_id"] == WID
    # no row is left behind waiting: every row is the parent or its submitted successor
    assert sorted(r["status"] for r in _rows(mgr).values()) == ["resubmitted", "submitted"]
    folder, script = (cap / "calls").read_text().split()[:2]
    assert (folder, Path(script).name) == (str(d), "NiO_sp.sh")


def test_numbered_step_type_is_resubmitted_with_its_steps_template(project, capsys):
    """A second SP at the plan's third step: the executor named its template ``submitcrystal23_sp_3.sh``."""
    root, mgr, cap = project
    _template(root / "workflow_scripts", "submitcrystal23_sp_3.sh")
    calc, d, fixed = _failed(mgr, root, "step_003_SP2/NiO_sp2", "NiO_sp2.d12", calc_type="SP2", step=3)
    out, parent, kid = _resubmitted(mgr, calc, fixed, capsys)
    assert "Running script generator: submitcrystal23_sp_3.sh" in out
    assert (parent["status"], kid["status"], Path(kid["input_file"]).name) == \
        ("resubmitted", "submitted", "NiO_sp2.d12")


def test_the_workflows_own_copy_of_its_templates_is_read(project, capsys):
    """An isolated workflow keeps its templates in ``.mace_context_<id>/workflow_scripts/``."""
    root, mgr, cap = project
    (root / "workflow_scripts" / "submitcrystal23_sp_1.sh").unlink()
    _template(root / f".mace_context_{WID}" / "workflow_scripts", "submitcrystal23_sp_1.sh")
    calc, d, fixed = _failed(mgr, root, "step_001_SP/NiO", "NiO.d12")
    out, parent, kid = _resubmitted(mgr, calc, fixed, capsys)
    assert "Running script generator: submitcrystal23_sp_1.sh" in out
    assert parent["status"] == "resubmitted" and kid["status"] == "submitted"


def test_two_recovered_branches_keep_their_own_names(project, capsys):
    root, mgr, cap = project
    names = []
    for i in (1, 3):
        calc, d, fixed = _failed(mgr, root, f"step_001_SP/NiO_sp_f{i}", f"NiO_sp_f{i}.d12", frame_branch=i)
        out, parent, kid = _resubmitted(mgr, calc, fixed, capsys)
        assert parent["status"] == "resubmitted"
        assert json.loads(kid["settings_json"])["frame_branch"] == i
        names.append((Path(kid["input_file"]).name, Path(kid["job_script"] or "").name))
    assert names == [("NiO_sp_f1.d12", "NiO_sp_f1.sh"), ("NiO_sp_f3.d12", "NiO_sp_f3.sh")]
    calls = [line.split() for line in (cap / "calls").read_text().splitlines()]
    assert [(Path(c[0]).name, Path(c[1]).name) for c in calls] == [("NiO_sp_f1", "NiO_sp_f1.sh"), ("NiO_sp_f3", "NiO_sp_f3.sh")]


# ---------------------------------------------------------------- mace recover, a real failed output
def test_mace_recover_resubmits_a_branch_row_of_a_workflow(tmp_path):
    """`mace recover` on the SCF stop of the corpus (FERMI ENERGY NOT IN INTERVAL) in a sampled-frame branch of
    a workflow whose first step is the SP: its dry run names the step's template and the branch's job; --yes
    submits it."""
    from fake_slurm import FakeSlurm
    from array_helpers import rows
    from queue_budget_helpers import own
    output = find_data("FAILED_QA/1_dia_b3lyp_fermi_not_in_interval.out")
    deck = find_data("SP/1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized.d12")
    fake = FakeSlurm(tmp_path / "fs")
    env = dict(fake.env)
    home = tmp_path / "home"
    home.mkdir()
    env.update(HOME=str(home), USER="tester", MACE_HOSTNAME="dev-amd20.hpcc.msu.edu")
    for k in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM", "NO_COLOR", "MACE_RECOVER_MAX_AGE_DAYS",
              "MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE"):
        env.pop(k, None)
    root = tmp_path / "proj"
    (root / "workflow_configs").mkdir(parents=True)
    for name in ("submitcrystal23_sp_1.sh", "submitcrystal23_opt_2.sh"):
        _template(root / "workflow_scripts", name)
    work = root / "workflow_outputs" / WID / "step_001_SP" / "NiO_sp_f3"
    work.mkdir(parents=True)
    shutil.copy(deck, work / "NiO_sp_f3.d12")
    shutil.copy(output, work / "NiO_sp_f3.out")
    sys.path.insert(0, str(REPO_ROOT))
    from mace.database.materials import MaterialDatabase
    db = root / "materials.db"
    mdb = MaterialDatabase(str(db))
    mdb.create_material("NiO", "C")
    cid = mdb.create_calculation(material_id="NiO", calc_type="SP", input_file=str(work / "NiO_sp_f3.d12"),
                                 work_dir=str(work), settings={"workflow_id": WID, "workflow_step": 1,
                                                               "workflow_calc_type": "SP", "frame_branch": 3})
    mdb.update_calculation_status(cid, "failed", slurm_job_id="12345", output_file=str(work / "NiO_sp_f3.out"))
    own(env, root)

    def recover(*args):
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "recover", "--db", str(db), *args],
                           cwd=str(root), env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout[-6000:] + p.stderr[-3000:]
        return p.stdout

    dry = recover("--dry-run")
    assert "submitcrystal23_sp_1.sh" in dry and "NiO_sp_f3.sh" in dry, dry
    assert "submitcrystal23_sp_2.sh" not in dry and "NiO_sp.sh" not in dry, dry
    out = recover("--yes")
    assert "Resubmitted 1 of 1 calculation(s)." in out, out
    (sb,) = fake.calls("sbatch")
    assert Path(sb["script"]).name == "NiO_sp_f3.sh" and Path(sb["cwd"]) == work
    after = rows(db)
    assert after[cid]["status"] == "resubmitted"
    (kid,) = [r for r in after.values() if r["calc_id"] != cid]
    assert (kid["status"], Path(kid["input_file"]).name) == ("submitted", "NiO_sp_f3.d12")
    assert json.loads(kid["settings_json"])["frame_branch"] == 3


# ---------------------------------------------------------------- whose output: the recovered run's results
# A recovered run keeps its parent's deck name in its folder, so it writes the output the failed run wrote and
# both rows record that output_file (1.1.6 the same for a workflow's later step: test_recovery_workflow_dir's
# A_sp.d12). The row that owns a finished output is the newest attempt, never the superseded one.
def _row_with(mgr, d, status, out, created_at=None):
    cid = mgr.db.create_calculation(material_id="NiO", calc_type="SP", input_file=str(d / "NiO_sp.d12"),
                                    work_dir=str(d))
    mgr.db.update_calculation_status(cid, status, output_file=str(out))
    if created_at:
        with mgr.db._get_connection() as conn:
            conn.execute("UPDATE calculations SET created_at = ? WHERE calc_id = ?", (created_at, cid))
    return cid


@pytest.mark.parametrize("statuses, owner", [
    (("completed",), 0),                       # a completed run extracted again finds itself
    (("resubmitted", "completed"), 1),         # the recovered run that completed
    (("resubmitted", "submitted"), 1),         # ... before the scan marked it completed
    (("completed", "pending"), 0),             # a run queued again: the finished output is the completed run's
    (("resubmitted", "failed", "held"), 2),    # the newest attempt that is not superseded
])
def test_the_row_of_a_finished_output_is_the_newest_attempt(project, statuses, owner):
    root, mgr, cap = project
    d = root / "workflow_outputs" / WID / "step_002_SP" / "NiO_sp"
    d.mkdir(parents=True)
    out = d / "NiO_sp.out"
    ids = [_row_with(mgr, d, s, out) for s in statuses]
    assert mgr._find_calculation_by_output_file(str(out))["calc_id"] == ids[owner]


def test_a_superseded_row_is_never_the_owner_even_when_newer(project):
    root, mgr, cap = project
    d = root / "workflow_outputs" / WID / "step_002_SP" / "NiO_sp"
    d.mkdir(parents=True)
    out = d / "NiO_sp.out"
    kid = _row_with(mgr, d, "submitted", out, created_at="2026-12-04T10:00:00")
    _row_with(mgr, d, "resubmitted", out, created_at="2026-12-04T11:00:00")
    assert mgr._find_calculation_by_output_file(str(out))["calc_id"] == kid


def test_a_recovered_rows_results_are_stored_on_its_own_row(project, capsys):
    """A branch row fails, is recovered (its successor keeps NiO_sp_f3.d12 and so NiO_sp_f3.out) and the
    successor completes: the output scan's extraction stores the results on the successor; the parent's row and
    properties are as they were."""
    root, mgr, cap = project
    done = find_data("SP/1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized.out")
    calc, d, fixed = _failed(mgr, root, "step_001_SP/NiO_sp_f3", "NiO_sp_f3.d12", frame_branch=3)
    out = d / "NiO_sp_f3.out"
    out.write_text("failed run\n")
    mgr.db.update_calculation_status(calc["calc_id"], "failed", output_file=str(out))
    calc = mgr.db.get_calculation(calc["calc_id"])
    _, parent, kid = _resubmitted(mgr, calc, fixed, capsys)
    assert Path(kid["input_file"]).name == "NiO_sp_f3.d12"
    shutil.copy(done, out)
    mgr.db.update_calculation_status(kid["calc_id"], "completed", output_file=str(out))
    before = _rows(mgr)[calc["calc_id"]]

    def props(cid):
        with sqlite3.connect(mgr.db_path) as conn:
            return [r[0] for r in conn.execute("SELECT property_name FROM properties WHERE calc_id = ?", (cid,))]
    assert props(calc["calc_id"]) == []
    mgr._extract_properties_for_completed_jobs([{"output_file": str(out)}])
    assert props(calc["calc_id"]) == [] and _rows(mgr)[calc["calc_id"]] == before
    assert any("energy" in p for p in props(kid["calc_id"])), props(kid["calc_id"])
