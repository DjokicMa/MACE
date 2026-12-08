"""Pins for the queue manager's completion tests and its callback path (P3-B2, no product edit).

`queue/manager.py` decides "completed or not" at two sites (`check_completed_or_failed_job` and
`classify_own_row`) from `categorize_output_file(...)[0].startswith('complete')`. The backend's
`CrystalRead.classify` gives the same verdict (part 1), the two sites give it today (part 2), and the
manager still calls `categorize_output_file` itself (part 3a: whoever routes the sites flips that half
on purpose). Part 3b pins the source of the two manager methods golden item 18 does not freeze.
Part 4 runs the real callback path on a staged suite folder."""
import ast
import hashlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from conftest import REPO_ROOT

MANAGER = REPO_ROOT / "mace" / "queue" / "manager.py"

DIAMOND_ROWS = 23      # part 4: the suite's 2-dense-3d/diamond outputs (P3-B1's SUITE_ROWS: 14, CRY-PROP-a's COOP and PATO, CRY-PROP-b's XFAC and POTM runs and SPOLBP's five)

EXTRA_BUCKETS = ("ongoing", "unknown", "time", "stopped", "orbitals_no_files", "cube_empty")

# sha256 of ast.get_source_segment() of the two methods at the P3-B2 base (CARRY 9); extract_and_store_properties
# re-recorded for FIX-P2a A3 (3ab584ac, PG-DB0-record): the callback also writes the folder build's run record
# (run_record.finish_build) after it stores a run's properties; nothing else in the method moved
EXTRACT_AND_STORE_PROPERTIES_SHA256 = "93ec421353a8cc4fc5f417f7866ffcda5868054d4ff822e24db48f2989726922"
# update_material_information re-recorded for F456-V1F-1: a properties run (.d3) of a material with no formula yet
# reads it from the material's own deck (source_file), not the folder's first CIF; its effect on the materials row is
# pinned by tests/test_int_fix_p456_reference_formula.py; the update_materials_table_info call is otherwise unchanged
UPDATE_MATERIAL_INFORMATION_SHA256 = "44f15f0b96ec8ab0bdcca96031e7ae199e18d663e7a6913656e9caab94cc7f6e"


def _all_buckets():
    from mace import completion_checker as cc
    names = set(cc.COMPLETED_BUCKETS) | set(cc.ERROR_PATTERNS) | set(cc.ERROR_DESCRIPTIONS)
    names |= {c.bucket for c in cc._CLASSES}
    names |= set(EXTRA_BUCKETS)
    return sorted(names)


def _is_completed(bucket):
    from mace.codes.crystal.read import bucket_outcome
    return bucket_outcome(bucket)[0] == "completed"


def test_bucket_equivalence():
    names = _all_buckets()
    print(names)
    assert len(names) >= 28, names   # 28 at the base (the brief said 30)
    for b in names:
        assert b.startswith("complete") == _is_completed(b), b


# ------------------------------------------------------------------ part 2

def _stub_path(tmp_path, monkeypatch):
    from corpus_golden.item_18 import make_stubs
    log = tmp_path / "sched.log"
    stubs = make_stubs(tmp_path / "stubs", log)
    monkeypatch.setenv("PATH", str(stubs) + os.pathsep + os.environ.get("PATH", ""))
    return log


def _manager(tmp_path, work):
    from mace.queue.manager import EnhancedCrystalQueueManager
    return EnhancedCrystalQueueManager(d12_dir=str(work), db_path=str(tmp_path / "materials.db"),
                                       enable_tracking=True, enable_error_recovery=True,
                                       max_recovery_attempts=3, organize_outputs=False)


class _RecordingDB:
    def __init__(self):
        self.calls = []

    def update_calculation_status(self, calc_id, status, **kw):
        self.calls.append((calc_id, status))


@pytest.fixture
def work(tmp_path):
    w = tmp_path / "work"
    w.mkdir()
    (w / "job.out").write_text("placeholder output\n", encoding="utf-8")
    return w


@pytest.mark.parametrize("bucket", _all_buckets())
def test_check_completed_or_failed_job_verdict(tmp_path, monkeypatch, work, bucket):
    from mace import completion_checker as cc
    _stub_path(tmp_path, monkeypatch)
    m = _manager(tmp_path, work)
    monkeypatch.setattr(cc, "categorize_output_file", lambda p: (bucket, ""))
    m.db = _RecordingDB()
    m.handle_completed_calculation = lambda calc_id: None
    m._handle_failed_unless_stale = lambda *a, **k: None
    m.check_completed_or_failed_job({"calc_id": "c1", "work_dir": str(work), "input_file": "job.d12"},
                                    "COMPLETED")
    assert m.db.calls == [("c1", "completed" if _is_completed(bucket) else "failed")]


@pytest.mark.parametrize("bucket", _all_buckets())
def test_classify_own_row_verdict(tmp_path, monkeypatch, work, bucket):
    from mace import completion_checker as cc
    import mace.queue.manager as mgr
    _stub_path(tmp_path, monkeypatch)
    m = _manager(tmp_path, work)
    m.db.create_material("mat", "C")
    cid = m.db.create_calculation("mat", "SP", input_file="job.d12", work_dir=str(work))
    m.db.update_calculation_status(cid, "running")
    row = m.db.get_calculation(cid)
    out = work / "job.out"
    monkeypatch.setattr(cc, "categorize_output_file", lambda p: (bucket, ""))
    monkeypatch.setattr(mgr, "own_rows", lambda db: [row])
    monkeypatch.setattr(m, "_own_output", lambda calc: out)
    for name in ("extract_and_store_input_settings", "update_file_records",
                 "extract_and_store_properties", "update_material_information"):
        monkeypatch.setattr(m, name, lambda *a, **k: None)
    m.classify_own_row()
    status = m.db.get_calculation(cid)["status"]
    assert status == ("completed" if _is_completed(bucket) else "running")


# ------------------------------------------------------------------ part 3

def _methods():
    src = MANAGER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            found[node.name] = (node, ast.get_source_segment(src, node))
    return found


@pytest.mark.parametrize("name", ["check_completed_or_failed_job", "classify_own_row"])
def test_manager_still_calls_categorize_output_file(name):
    node, seg = _methods()[name]
    imports = [n for n in ast.walk(node) if isinstance(n, ast.ImportFrom)
               and n.module == "mace.completion_checker"
               and any(a.name == "categorize_output_file" for a in n.names)]
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "categorize_output_file"]
    starts = [n for n in ast.walk(node) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == "startswith"
              and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "complete"]
    assert imports and calls and starts, name


@pytest.mark.parametrize("name,digest", [
    ("extract_and_store_properties", EXTRACT_AND_STORE_PROPERTIES_SHA256),
    ("update_material_information", UPDATE_MATERIAL_INFORMATION_SHA256),
])
def test_unfrozen_methods_are_byte_identical(name, digest):
    seg = _methods()[name][1]
    now = hashlib.sha256(seg.encode("utf-8")).hexdigest()
    assert now == digest, (
        f"{name} changed; golden item 18 does not freeze it (CARRY 9). If intended: keep the callback's "
        f"update_materials_table_info call (in update_material_information) call for call, or add a unit test "
        f"that pins its effect on the materials row; then recompute the literal as the sha256 of ast.get_source_segment(<manager.py "
        f"source>, <the {name} FunctionDef>) (_methods()[{name!r}][1] here; now {now}) and update it on purpose.")


# ------------------------------------------------------------------ part 4

CHILD = textwrap.dedent('''
    import sys
    sys.path.insert(0, {repo!r})
    from pathlib import Path
    from mace.queue.manager import EnhancedCrystalQueueManager
    m = EnhancedCrystalQueueManager(d12_dir=".", db_path={db!r}, enable_tracking=True,
                                    enable_error_recovery=True, max_recovery_attempts=3,
                                    organize_outputs=False)
    m.workflow_enabled = False
    m.auto_submit_followups = False
    from mace.database.populate_completed_jobs import scan_for_completed_calculations, populate_database
    populate_database(scan_for_completed_calculations(Path.cwd()), m.db)
    rows = sorted(m.db.get_calculations_by_status("completed"), key=lambda r: str(r.get("output_file")))
    assert rows, "no rows were created"
    for row in rows:
        m.db.update_calculation_status(row["calc_id"], "running")
        row = m.db.get_calculation(row["calc_id"])
        m.check_completed_or_failed_job(row, "COMPLETED")
    final = [m.db.get_calculation(r["calc_id"])["status"] for r in rows]
    print("FINAL", len(final), sorted(set(final)))
''')


def test_callback_completes_rows_on_todays_path(tmp_path):
    from corpus_golden.item_18 import make_stubs
    from mace.examples_suite import copy_suite
    suite = copy_suite(tmp_path / "suite", hydrated=True)
    folder = suite / "2-dense-3d" / "diamond"
    assert folder.is_dir()
    db = tmp_path / "materials.db"
    assert not str(db.resolve()).startswith(str(folder.resolve()) + os.sep)
    log = tmp_path / "sched.log"
    stubs = make_stubs(tmp_path / "stubs", log)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PATH"] = str(stubs) + os.pathsep + env.get("PATH", "")
    env.pop("MACE_WORKFLOW_ID", None)
    p = subprocess.run([sys.executable, "-c", CHILD.format(repo=str(REPO_ROOT), db=str(db))],
                       cwd=str(folder), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=900)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-4000:]
    assert "Error checking output file" not in out, out[-4000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("FINAL")]
    assert line and line[-1] == "FINAL %d ['completed']" % DIAMOND_ROWS, out[-4000:]
    assert not log.exists() or not log.read_text(encoding="utf-8").strip()
