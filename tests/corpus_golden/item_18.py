"""Golden item 18: the queue callback's two database ingestion paths, on a fresh materials.db.

The queue manager has its own copy of the property ingestion (duplicate D7):
`EnhancedCrystalQueueManager.extract_and_store_properties` runs its own
CrystalPropertyExtractor with skip_derived, beside the `populate_completed_jobs`
copy that item 6's `db` kind freezes through `mace analyze --extract-properties`.
This item freezes the manager's copy, dumped with item 6's canonical dump
(imported, never edited), so a refactor that folds the two must show any
difference here. Two case kinds, each a child process started through python -c
with the scans sorted (item 6's SORTED_SCAN_PATCH):

    sweep   the completion callback's first step,
            EnhancedCrystalQueueManager._populate_completed_jobs_from_outputs():
            scan_for_completed_calculations(cwd) + populate_database, then
            _extract_properties_for_completed_jobs (extract_and_store_properties,
            update_material_information).
    job     a job that left the queue: the rows the sweep's populate_database
            would create are set to `running`, re-read, and each goes through
            check_completed_or_failed_job(row, "COMPLETED") (own_job=False and a
            terminal slurm_state call no scheduler): it categorizes the output,
            moves the row to completed with its output_file and calls
            handle_completed_calculation (input settings, file records, property
            extraction, material information), follow-ups off. The population of
            the rows is a harness step (populate_database without the sweep's
            extraction); in production the rows come from submission.

Not frozen: classify_own_row (needs a job id and the queue; owner P7-C).

Inputs: every examples/suite/<archetype>/<material>/ (8 sweep, 8 job) and, with
the corpus, every test/<FOLDER>/ holding outputs (sweep). Staging is item 6's
(a decompressed suite copy; a symlink farm over the read-only corpus). The
database lives in the work folder outside the staged folder. A stub folder
first on PATH holds squeue, sbatch, sacct, scancel, scontrol, sacctmgr and sinfo
scripts that log their argv and exit 1; a logged call fails the case. The child
puts ctx.repo first on sys.path and records mace.__file__ in the work folder, outside the staged one; produce() refuses a
mace outside ctx.repo. Artifacts: item 6's canonical dump of materials.db and
rc.json, every float rounded by item 6's normalize(). The child's stdout and stderr are not pinned.

Captured on a tree whose product equals bbf7f2de, checked at the tip.
"""
import os
import subprocess
import sys
from pathlib import Path

from corpus_golden import item_06 as I6
from corpus_golden.run import Case, case_id_from_path

ITEM = 18
TITLE = "queue callback ingestion: sweep and job paths, fresh materials.db dump"
MASKS = I6.MASKS
ENV = dict(I6.ENV)
TIMEOUT = 1800
CORPUS = True

# item 6's rounding of every float (one rule for both items)
normalize = I6.normalize
SCHEDULER_STUBS = ("squeue", "sbatch", "sacct", "scancel", "scontrol", "sacctmgr", "sinfo")

DRIVER_HEAD = '''import sys; sys.path.insert(0, %(repo)r)
import mace; open(%(seen)r, "w").write(mace.__file__)
from pathlib import Path
from mace.queue.manager import EnhancedCrystalQueueManager
m = EnhancedCrystalQueueManager(d12_dir=".", db_path=%(db)r, enable_tracking=True, enable_error_recovery=True, max_recovery_attempts=3, organize_outputs=False)
'''
DRIVER_SWEEP = "m._populate_completed_jobs_from_outputs()\n"
DRIVER_JOB = '''m.workflow_enabled = False
m.auto_submit_followups = False
from mace.database.populate_completed_jobs import scan_for_completed_calculations, populate_database
populate_database(scan_for_completed_calculations(Path.cwd()), m.db)
rows = sorted(m.db.get_calculations_by_status("completed"), key=lambda r: (str(r.get("output_file")), str(r.get("input_file"))))
for row in rows:
    m.db.update_calculation_status(row["calc_id"], "running")
    row = m.db.get_calculation(row["calc_id"])
    m.check_completed_or_failed_job(row, "COMPLETED")
'''


def build_driver(kind, repo, db, seen):
    """The child's script (after SORTED_SCAN_PATCH); it begins with the sys.path line."""
    body = {"sweep": DRIVER_SWEEP, "job": DRIVER_JOB}[kind]
    return DRIVER_HEAD % {"repo": str(repo), "db": str(db), "seen": str(seen)} + body


# ---------------------------------------------------------------- cases

def cases(ctx):
    out = []
    suite = ctx.repo / I6.SUITE
    for arche in sorted((suite / a["folder"] for a in I6.json.loads((suite / "MANIFEST.json").read_text())["archetypes"]), key=lambda p: p.name):
        for mat in sorted((p for p in arche.iterdir() if p.is_dir()), key=lambda p: p.name):
            material = "%s/%s" % (arche.name, mat.name)
            need = I6._requires([I6._calc_of(r) for r in I6._suite_outputs(mat)])
            for kind in ("sweep", "job"):
                out.append(Case(case_id_from_path("suite/" + material, kind), "repo",
                                {"kind": kind, "suite": material}, need))
    if ctx.corpus is not None:
        for folder, _ in I6._corpus_folders(ctx.corpus):
            out.append(Case(case_id_from_path(folder, "sweep"), "corpus",
                            {"kind": "sweep", "folder": folder}, I6._requires([folder])))
    ids = [c.id for c in out]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError("duplicate case ids: %s" % ", ".join(dup))
    return out


# ---------------------------------------------------------------- stubs

def make_stubs(stub_dir: Path, log: Path):
    """Executable scheduler stand-ins that log their argv to `log` and exit 1."""
    stub_dir.mkdir(parents=True, exist_ok=True)
    for name in SCHEDULER_STUBS:
        path = stub_dir / name
        path.write_text('#!/bin/sh\necho "%s $*" >> "%s"\nexit 1\n' % (name, log), encoding="utf-8")
        path.chmod(0o755)
    return stub_dir


# ---------------------------------------------------------------- produce

def produce(case, ctx):
    kind = case.params["kind"]
    guard = None
    if case.source == "corpus":
        I6._require_read_only(ctx.corpus)
        root, folder, targets, folders = I6._corpus_farm(ctx, case.params["folder"])
        guard = (root, targets, folders)
        before = I6._snapshot(*guard)
    else:
        folder = I6._suite_copy(ctx, case.params["suite"])
    db = ctx.workdir / "materials.db"
    real_db, real_folder = os.path.realpath(str(db)), os.path.realpath(str(folder))
    if real_db == real_folder or real_db.startswith(real_folder + os.sep):
        raise RuntimeError("the database is inside the staged folder")
    log = ctx.workdir / "slurm_calls.log"
    stubs = make_stubs(ctx.workdir / "stubs", log)
    env = dict(ctx.env)
    env["PATH"] = str(stubs) + os.pathsep + env.get("PATH", "")
    env.pop("MACE_WORKFLOW_ID", None)
    script = I6.SORTED_SCAN_PATCH + build_driver(kind, ctx.repo, db, ctx.workdir / "mace_path.txt")
    proc = subprocess.run([sys.executable, "-c", script], env=env, cwd=str(folder), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=TIMEOUT - 60)
    (ctx.workdir / "child.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    if log.is_file() and log.read_text(encoding="utf-8").strip():
        raise RuntimeError("the scheduler was called: %s" % log.read_text(encoding="utf-8")[:500])
    seen = ctx.workdir / "mace_path.txt"
    if not seen.is_file():
        raise RuntimeError("the child did not import mace (exit %d): %s" % (proc.returncode, proc.stderr[-2000:]))
    mace_file = os.path.realpath(seen.read_text(encoding="utf-8"))
    repo = os.path.realpath(str(ctx.repo))
    if not mace_file.startswith(repo + os.sep):
        raise RuntimeError("mace was imported from %s, not from %s" % (mace_file, repo))
    if not db.is_file():
        raise RuntimeError("no database (exit %d): %s" % (proc.returncode, proc.stderr[-2000:]))
    if guard is not None and I6._snapshot(*guard) != before:
        raise RuntimeError("the corpus changed during the case (a write through a link or into test/)")
    strip = [str(ctx.workdir), os.path.realpath(str(ctx.workdir))]
    if ctx.corpus is not None:
        strip += [str(ctx.corpus), os.path.realpath(str(ctx.corpus))]
    conn = I6.open_ro(db)
    try:
        arts = I6.dump_db(conn, workdir=ctx.workdir, strip=strip, version=I6._mace_version(), rc=proc.returncode)
    finally:
        conn.close()
    arts["rc.json"] = {"rc": proc.returncode}
    return arts
