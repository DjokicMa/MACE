"""`mace submit` records each job it submits by default, and only records it (UXR2-TRK1; round 227 item 1).

The job scripts and the SLURM calls are those of `mace submit --no-track` (1.1.6's route); after each successful
sbatch one row in ./materials.db of the working folder: status submitted, the job id, ``run_mode = "submitted"``.
--no-track and --nosubmit open no database; a workflow's folder and a phonopy displacement set record nothing
and say so. A job whose completion step did not settle its row is settled by `mace status` and
`mace recover` (settle_left_queue): the queue manager's own row path, nothing submitted. Real `mace_cli` with the
logging fake SLURM (tests/fake_slurm.py)."""
import json
import re
import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from conftest import find_data
from fake_slurm import FakeSlurm
from test_array_default_path_golden import SP_D12, _env, _mace

FAILED_SCF = "FAILED_QA/1_dia_b3lyp_fermi_not_in_interval.out"
IN_WORKFLOW = ("Not recorded: this folder belongs to a workflow, whose steps are recorded in the workflow's own "
               "database.")
PHONOPY_SET = "Not recorded: a phonopy displacement set; its results are recorded by mace analyze phonopy."


def _box(tmp_path, state=None):
    fake = FakeSlurm(tmp_path / "fs", state)
    return fake, _env(tmp_path, fake)


def _ok(r):
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-3000:]
    return r


def _rows(db):
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        return [dict(r) for r in c.execute("SELECT * FROM calculations ORDER BY created_at")]


def _mode(row):
    return json.loads(row["settings_json"] or "{}").get("run_mode")


def _calls(fake, root):
    """every SLURM call (tool, argv, folder), the box's own path written <ROOT>"""
    return [json.loads(json.dumps([c["tool"], c["argv"], c.get("cwd")]).replace(str(root), "<ROOT>"))
            for c in fake.calls()]


def _script(root, name="dia"):
    """the job script, the box's own path written <ROOT> (its checksum line covers the path)"""
    text = (root / f"{name}.sh").read_text().replace(str(root.resolve()), "<ROOT>").replace(str(root), "<ROOT>")
    return re.sub(r"(cksum of the lines above: )\d+ \d+", r"\1<CKSUM>", text)


def _age(db, calc_id, seconds=3600):
    then = (datetime.now() - timedelta(seconds=seconds)).isoformat()
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET submitted_at = ?, created_at = ? WHERE calc_id = ?", (then, then, calc_id))


def test_a_plain_submit_records_the_job_and_changes_nothing_else(tmp_path):
    runs = {}
    for how in ("plain", "no-track"):
        root = tmp_path / how
        root.mkdir()
        (root / "dia.d12").write_text(SP_D12)
        fake, env = _box(root)
        r = _ok(_mace(root, env, "submit", "dia.d12", *(["--no-track"] if how == "no-track" else [])))
        runs[how] = (root, fake, r)
    root, fake, r = runs["plain"]
    nroot, nfake, _ = runs["no-track"]
    assert _script(root) == _script(nroot)
    assert _calls(fake, root) == _calls(nfake, nroot)
    assert not (nroot / "materials.db").exists()
    (row,) = _rows(root / "materials.db")
    assert (row["status"], row["slurm_job_id"], _mode(row)) == ("submitted", "5000", "submitted")
    assert row["input_file"] == str((root / "dia.d12").resolve()) or row["input_file"] == str(root / "dia.d12")


def test_scratch_choices_are_honored_and_recorded(tmp_path):
    scripts = {}
    for how, opt in (("plain", []), ("no-track", ["--no-track"])):
        for choice in (["--no-scratch"], ["--scratch", "sc"]):
            root = tmp_path / how / choice[0].strip("-")
            root.mkdir(parents=True)
            (root / "dia.d12").write_text(SP_D12)
            fake, env = _box(root)
            _ok(_mace(root, env, "submit", "dia.d12", *choice, *opt))
            scripts[(how, choice[0])] = _script(root)
            if how == "plain":
                (row,) = _rows(root / "materials.db")
                assert row["status"] == "submitted" and _mode(row) == "submitted"
    for choice in ("--no-scratch", "--scratch"):
        assert scripts[("plain", choice)] == scripts[("no-track", choice)]


def test_nosubmit_opens_no_database(tmp_path):
    (tmp_path / "dia.d12").write_text(SP_D12)
    fake, env = _box(tmp_path)
    _ok(_mace(tmp_path, env, "submit", "--nosubmit", "dia.d12"))
    assert not (tmp_path / "materials.db").exists()


def test_a_deck_in_another_folder_is_recorded_in_the_working_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.d12").write_text(SP_D12)
    fake, env = _box(tmp_path)
    _ok(_mace(tmp_path, env, "submit", "sub/x.d12"))
    (row,) = _rows(tmp_path / "materials.db")
    assert row["slurm_job_id"] == "5000" and Path(row["work_dir"]).name == "sub"
    assert not (tmp_path / "sub" / "materials.db").exists()      # after mace submit returns (its job makes one)


def test_an_array_is_one_row_per_task(tmp_path):
    d = tmp_path / "decks"
    d.mkdir()
    for name in ("a", "b"):
        (d / f"{name}.d12").write_text(SP_D12.replace("TESTGEOM", name))
    fake, env = _box(tmp_path)
    _ok(_mace(tmp_path, env, "submit", "--array", "decks"))
    rows = _rows(tmp_path / "materials.db")
    assert sorted(r["slurm_job_id"] for r in rows) == ["4242_0", "4242_1"], rows
    assert {_mode(r) for r in rows} == {"submitted"}


def test_jobs_from_the_reserve_are_recorded(tmp_path):
    d = tmp_path / "decks"
    d.mkdir()
    for name in ("a", "b"):
        (d / f"{name}.d12").write_text(SP_D12.replace("TESTGEOM", name))
    fake, env = _box(tmp_path, {"max_submit": 1})
    env["MACE_QUEUE_STATE_DIR"] = str(tmp_path / "qs")
    r = _mace(tmp_path, env, "submit", "--yes", "decks")
    rows = _rows(tmp_path / "materials.db")
    ids = [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]]
    assert len(rows) == len([x for x in rows if x["slurm_job_id"]]) >= 1, r.stdout + r.stderr
    assert len(rows) == len({x["slurm_job_id"] for x in rows}), rows
    assert ids, r.stdout + r.stderr


def _submitted_failed(tmp_path, fake, env, folder="."):
    """dia.d12 submitted by a plain mace submit; its SCF stopped and its job left the queue, no callback ran."""
    deck_dir = tmp_path / folder
    deck_dir.mkdir(exist_ok=True)
    (deck_dir / "dia.d12").write_text(SP_D12)
    _ok(_mace(tmp_path, env, "submit", str(Path(folder) / "dia.d12")))
    (row,) = _rows(tmp_path / "materials.db")
    shutil.copy(find_data(FAILED_SCF), deck_dir / "dia.out")
    fake.remove_record(row["slurm_job_id"])
    fake.update(sacct={row["slurm_job_id"]: [[row["slurm_job_id"], "FAILED", "2026-11-28T10:00:00"]]})
    _age(tmp_path / "materials.db", row["calc_id"])
    return row


def test_mace_status_settles_a_job_that_left_the_queue(tmp_path):
    fake, env = _box(tmp_path)
    row = _submitted_failed(tmp_path, fake, env)
    before = len([c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]])
    r = _ok(_mace(tmp_path, env, "status"))
    (now,) = _rows(tmp_path / "materials.db")
    assert now["status"] == "failed" and now["error_type"] == "convergence_error", r.stdout
    assert f"Settled {row['calc_id']}: failed (" in r.stdout and "); its job left the queue." in r.stdout, r.stdout
    assert len([c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]]) == before


FINISHED_SP = "SP/1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized.out"
END = "2026-11-28T10:00:00"


def _settled(root, output, slurm_state, by):
    """dia.d12 submitted by a plain mace submit; its job wrote ``output`` and left the queue in ``slurm_state``; the
    row then settled ``by`` the job's own completion step or by `mace status`. The row, the box's path written
    <ROOT>."""
    from test_recorded_rows_not_recovered import _job_callback
    root.mkdir()
    fake, env = _box(root)
    (root / "dia.d12").write_text(SP_D12)
    _ok(_mace(root, env, "submit", "dia.d12"))
    (row,) = _rows(root / "materials.db")
    job = row["slurm_job_id"]
    shutil.copy(find_data(output), root / "dia.out")
    fake.remove_record(job)
    fake.update(sacct={job: [[job, slurm_state, END]]})
    _age(root / "materials.db", row["calc_id"])
    if by == "callback":
        r = _ok(_job_callback(env, root, job))
        assert "Settled" not in r.stdout + r.stderr
    else:
        r = _ok(_mace(root, env, "status"))
        assert f"Settled {row['calc_id']}: " in r.stdout, r.stdout + r.stderr
    (now,) = _rows(root / "materials.db")
    assert now["status"] in ("completed", "failed"), r.stdout[-3000:] + r.stderr[-3000:]
    text = json.dumps(now).replace(str(root.resolve()), "<ROOT>").replace(str(root), "<ROOT>")
    return json.loads(text)


# The values only one writer can know or that are the clock of a write: the row's own id and its write times
# (completed_at is the time the row is settled on both paths: the scheduler's end time is stored by neither), the
# deck reader's extraction_timestamp, and the job's node (settings host and cpu_model: only the job's own
# completion step runs on it).
CLOCK = ("calc_id", "created_at", "submitted_at", "updated_at", "completed_at")
OWN_NODE = ("host", "cpu_model")


def _comparable(row):
    out = {k: v for k, v in row.items() if k not in CLOCK}
    for key, drop in (("settings_json", OWN_NODE), ("input_settings_json", ("extraction_timestamp",))):
        if out.get(key):
            out[key] = {k: v for k, v in json.loads(out[key]).items() if k not in drop}
    return out


def test_the_callback_and_mace_status_settle_a_row_alike(tmp_path):
    """C3-871: one row path. The same job, once settled by its own completion step and once by `mace status`
    (settle_left_queue): the two rows have the same fields with the same values, for a run that finished and for
    one that failed (status, class, message, output, run columns), apart from the CLOCK and OWN_NODE
    values above."""
    for name, output, state in (("finished", FINISHED_SP, "COMPLETED"), ("failed", FAILED_SCF, "FAILED")):
        rows = {by: _settled(tmp_path / f"{name}-{by}", output, state, by) for by in ("callback", "status")}
        assert sorted(rows["callback"]) == sorted(rows["status"])
        assert all(rows[by]["completed_at"] for by in rows), rows
        cb, st = _comparable(rows["callback"]), _comparable(rows["status"])
        # the scheduler's end state: a failed row settled after its job left the queue holds the state sacct
        # gives; the job's own completion step runs inside the job, before there is one (as the queue's sweep)
        if cb["slurm_state"] != st["slurm_state"]:
            assert (name, cb["slurm_state"], st["slurm_state"]) == ("failed", None, state)
            cb["slurm_state"] = st["slurm_state"]
        assert {k: (cb[k], st[k]) for k in cb if cb[k] != st[k]} == {}, name
        assert cb["status"] == ("completed" if name == "finished" else "failed")
        assert cb["settings_json"]["run_mode"] == "submitted"
        if name == "failed":
            assert cb["error_type"] == "convergence_error" and cb["error_message"], cb


def test_mace_recover_dry_run_settles_it_too(tmp_path):
    fake, env = _box(tmp_path)
    row = _submitted_failed(tmp_path, fake, env)
    r = _ok(_mace(tmp_path, env, "recover", "--dry-run"))
    assert f"Settled {row['calc_id']}: failed (" in r.stdout, r.stdout
    assert _rows(tmp_path / "materials.db")[0]["status"] == "failed"


def test_the_settle_read_needs_the_queue_an_old_row_and_its_folder(tmp_path):
    fake, env = _box(tmp_path)
    row = _submitted_failed(tmp_path, fake, env)
    fake.update(fail={"squeue": "squeue: error: slurm_load_jobs error"})
    r = _ok(_mace(tmp_path, env, "status"))
    assert "Settled" not in r.stdout and _rows(tmp_path / "materials.db")[0]["status"] == "submitted"
    fake.update(fail={})
    _age(tmp_path / "materials.db", row["calc_id"], seconds=60)          # younger than PHANTOM_AGE_S
    r = _ok(_mace(tmp_path, env, "status"))
    assert "Settled" not in r.stdout and _rows(tmp_path / "materials.db")[0]["status"] == "submitted"
    _age(tmp_path / "materials.db", row["calc_id"])
    with sqlite3.connect(tmp_path / "materials.db") as c:               # a database copied from elsewhere
        c.execute("UPDATE calculations SET work_dir = ? WHERE calc_id = ?", ("/nonexistent/dia", row["calc_id"]))
    r = _ok(_mace(tmp_path, env, "status"))
    assert "Settled" not in r.stdout and _rows(tmp_path / "materials.db")[0]["status"] == "submitted"


def test_no_track_opens_no_database(tmp_path):
    (tmp_path / "dia.d12").write_text(SP_D12)
    fake, env = _box(tmp_path)
    _ok(_mace(tmp_path, env, "submit", "--no-track", "dia.d12"))
    assert not (tmp_path / "materials.db").exists()       # after mace submit returns


def test_no_track_with_track_is_refused(tmp_path):
    (tmp_path / "dia.d12").write_text(SP_D12)
    fake, env = _box(tmp_path)
    r = _mace(tmp_path, env, "submit", "--no-track", "--track", "dia.d12")
    assert r.returncode == 2 and "--no-track" in r.stderr, r.stdout + r.stderr
    assert fake.calls("sbatch") == []


def test_a_workflow_folder_records_nothing(tmp_path):
    (tmp_path / "workflow_configs").mkdir()
    (tmp_path / "dia.d12").write_text(SP_D12)
    fake, env = _box(tmp_path)
    r = _ok(_mace(tmp_path, env, "submit", "dia.d12"))
    assert (r.stdout + r.stderr).count(IN_WORKFLOW) == 1, r.stdout + r.stderr
    assert not (tmp_path / "materials.db").exists()
    assert len([c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]]) == 1


def test_a_phonopy_displacement_set_is_not_recorded(tmp_path):
    s = tmp_path / "set"
    s.mkdir()
    for name in ("disp-001", "disp-002"):
        (s / f"{name}.d12").write_text(SP_D12)
    (s / "phonopy_disp.yaml").write_text("phonopy:\n")
    (s / "mace_phonopy.json").write_text("{}\n")
    fake, env = _box(tmp_path)
    r = _ok(_mace(tmp_path, env, "submit", "set"))
    assert (r.stdout + r.stderr).count(PHONOPY_SET) == 1, r.stdout + r.stderr
    db = tmp_path / "materials.db"
    assert not db.exists() or _rows(db) == []


def test_same_named_decks_of_two_folders_are_two_materials(tmp_path):
    for folder, a in (("projA", "3.5"), ("projB", "3.6")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "NiO.d12").write_text(SP_D12.replace("\n3.5\n", f"\n{a}\n"))
    fake, env = _box(tmp_path)
    ra = _ok(_mace(tmp_path, env, "submit", "projA/NiO.d12"))
    rb = _ok(_mace(tmp_path, env, "submit", "projB/NiO.d12"))
    rows = _rows(tmp_path / "materials.db")
    assert sorted(r["material_id"] for r in rows) == ["NiO", "NiO_projB"], rows
    assert "Note:" not in ra.stderr and rb.stderr.count("Note:") == 1, ra.stderr + rb.stderr


def test_the_same_deck_from_two_folders_is_one_material(tmp_path):
    for folder in ("projA", "projB"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "NiO.d12").write_text(SP_D12)
    fake, env = _box(tmp_path)
    ra = _ok(_mace(tmp_path, env, "submit", "projA/NiO.d12"))
    rb = _ok(_mace(tmp_path, env, "submit", "projB/NiO.d12"))
    assert sorted(r["material_id"] for r in _rows(tmp_path / "materials.db")) == ["NiO", "NiO"]
    assert "Note:" not in ra.stderr + rb.stderr
