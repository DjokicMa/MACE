"""Golden item 21: what `mace recover --prepare-only` writes and prints for the
real failure outputs, through mace_cli.

Item 7 freezes the error class of every corpus output; nothing froze the
recovery action per class (the fixed deck, the bumped job script, the restart
staging, the command printed to submit them). This item does, before the
recovery handlers are reworked.

Cases (one failed calculation each, cap below):

    corpus  every corpus output of item 7's CORPUS_DIRS whose class (the
            detector's error_type, which crystal_errors.classify and the queue
            manager's analyze_calculation_error agree on) is one the recovery
            configuration handles: found once by classifying all 707 outputs
            on the W12 base tree (CORPUS_CASES). The deck that ran is not in
            the corpus for any of them, so each is staged with the deck and job
            script of the corpus run of the same material and kind, under that
            run's name (tests/test_recover_prepares_only.py pairs the OOM
            output the same way). class -> cases: convergence_error 1,
            memory_error 2. No corpus .o log says "DUE TO TIME LIMIT", so the
            corpus has no timeout case.
    repo    the committed failure fixtures tests/data/opt_restart (real HPCC
            runs, see tests/test_opt_timeout_restart_samples.py): tqc_agbr's
            RESTART rerun cut off by the walltime (timeout_error), staged with
            its job's scratch record pointing at a scratch folder that holds
            OPTINFO.DAT ("present": RESTART) or not ("absent": a fresh
            optimization from the best point); tqb_pto's RESTART rerun that
            aborted on a collapsed trust radius (opt_trust_radius_error).
            Their job script is JOB_SCRIPT, the CRYSTAL template's lines up to
            the run (a corpus job script, OPT/1_dia_opt_rev1.sh lines 1-29),
            under the fixture's name.

Cap: at most CAP_PER_CLASS cases of a class (in sorted order) and CAP_TOTAL in
all; cap_cases() applies it and cases() prints the count when it cuts.

Staging: copies under <work>/run (never in place; the corpus is only read),
fixed mtimes, and <work>/materials.db holding one 'failed' calculation with
the case's error type (seeded with the product's MaterialDatabase in a child
with the same environment). The child is `<python> <repo>/mace_cli recover
--action recover --prepare-only --db materials.db` in <work>, with PYTHONPATH
set to ctx.repo in this item's child environment only and a fake SLURM
(tests/fake_slurm.py, its default state: every --test-only is accepted) first
on PATH, since the timeout recovery asks sbatch, scontrol and sacctmgr for the
queue's walltime limit. A one-line probe with the same environment records
mace.__file__ and produce() refuses a mace outside ctx.repo.

Artifacts:
    files.json        every file under <work>/run and <work>/scratch that the
                      command created, changed or removed, by name; a new file
                      that is a byte copy of a staged file (a kept output, a
                      deck backup) names its source instead of being pinned
    file.<name>       the text of every other created or changed file (the
                      fixed deck, the bumped job script); the staged job stem
                      in a name is written JOB
    commands.json     the "Prepared recovery for N" count, whether the
                      "submits nothing" line was printed, and the commands
                      printed to submit the prepared files
    slurm_calls.json  the SLURM commands run (tool and argv; nothing may be a
                      submission)
    rc.json           the exit code
Stderr and the other progress lines are not pinned.

Masked: paths (the harness's @TMP@, @REPO@, @CORPUS@ tokens) and the
recovery file-name stamp _recovery_YYYYMMDD_HHMMSS (datetime.now() at the
time of the run; also the only time the pinned texts hold) as
_recovery_@STAMP@. The child's USER is the harness's fixed "tester"; no host
name reaches a pinned text. Nothing else is masked: a deck value, a job
script directive or a command keeps every character.

Not frozen: shrink_error, finalrun_loop, opt_unconverged_error and
disk_space_error (no corpus or committed failure output has them), the
materials.db rows the command adds, and plain `mace recover` (it resubmits).

Captured on a tree whose product equals bbf7f2de, checked at the tip.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from corpus_golden.run import Case, case_id_from_path, check_child

ITEM = 21
TITLE = "mace recover --prepare-only: the files written and the commands printed for real failure outputs"
MASKS = ()
ENV = {"MACE_FOLDER_SETTINGS": "none"}
TIMEOUT = 300
CORPUS = True

CAP_PER_CLASS = 40
CAP_TOTAL = 300

# (failure output, error type, corpus run whose .d12 and .sh are staged with it, calc type).
CORPUS_CASES = (
    ("FAILED_QA/1_dia_b3lyp_fermi_not_in_interval.out", "convergence_error", "OPT/1_dia_opt_rev1", "OPT"),
    ("FAILED_QA/3_dia3_opt_killed_signal9_oom.out", "memory_error", "OPT/3_dia3_opt_rev1", "OPT"),
    ("FAILED_QA/T7_sp_killed_signal9_scf_converged.out", "memory_error",
     "SP/3,4^2T7_CA_BULK_OPTGEOM_TZ_opt_B3LYP-D3-D3_optimized_rev1_sp_B3LYP-D3-D3_optimized", "SP"),
)

FIXTURES = Path("tests") / "data" / "opt_restart"
# (job, error type, scratch state, the fixture files staged as they are).
REPO_CASES = (
    ("tqb_pto", "opt_trust_radius_error", "none", ("tqb_pto.d12", "tqb_pto.out", "tqb_pto.out.timeout1")),
    ("tqc_agbr", "timeout_error", "absent", ("tqc_agbr.d12", "tqc_agbr.out", "tqc_agbr.out.timeout1")),
    ("tqc_agbr", "timeout_error", "present", ("tqc_agbr.d12", "tqc_agbr.out", "tqc_agbr.out.timeout1")),
)
SCRATCH_STATES = ("none", "absent", "present")

# The CRYSTAL template's job script up to the run (the corpus's OPT/1_dia_opt_rev1.sh, lines 1-29).
JOB_SCRIPT = """#!/bin/bash --login
#SBATCH -J {job}
#SBATCH -o {job}-%J.o
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=24
#SBATCH -A lab_q
#SBATCH -N 1
#SBATCH -t 7-00:00:00
#SBATCH --mem-per-cpu=5G
#SBATCH --exclude=agg-[011-012],amr-[163,178-179]
export JOB={job}
export DIR=$SLURM_SUBMIT_DIR
export scratch=$SCRATCH/crys23

echo "submit directory: "
echo $SLURM_SUBMIT_DIR

module purge
module load CRYSTAL/23-intel-2023a
module load Python/3.11.3-GCCcore-12.3.0
module load Python-bundle-PyPI/2023.06-GCCcore-12.3.0

mkdir  -p $scratch/$JOB
cp $DIR/$JOB.d12  $scratch/$JOB/INPUT
cd $scratch/$JOB

I_MPI_HYDRA_BOOTSTRAP="ssh" mpirun -n $SLURM_NTASKS $EBROOTCRYSTAL/bin/Pcrystal 2>&1 >& $DIR/${{JOB}}.out
#srun Pcrystal 2>&1 >& $DIR/${{JOB}}.out
cp fort.9 ${{DIR}}/${{JOB}}.f9
"""

MTIME_NS = 946684800 * 10**9                    # 2000-01-01T00:00:00Z, every staged file
STAMP = (re.compile(r"_recovery_\d{8}_\d{6}"), "_recovery_@STAMP@")
NEXT_HEADER = "Next, submit the prepared recovery files:"
NOTHING_SUBMITTED_WORDS = "it submits nothing"
PREPARED_RE = re.compile(r"^Prepared recovery for (\d+) calculation")
TEXT_LIMIT = 1 << 20                            # a written file larger than this is pinned by sha256


# ---------------------------------------------------------------- cases

def cap_cases(cases_):
    """At most CAP_PER_CLASS cases per error class (in the given, sorted,
    order) and CAP_TOTAL in all; (kept, number cut)."""
    kept, per = [], {}
    for c in cases_:
        cls = c.params["error_type"]
        if per.get(cls, 0) >= CAP_PER_CLASS or len(kept) >= CAP_TOTAL:
            continue
        per[cls] = per.get(cls, 0) + 1
        kept.append(c)
    return kept, len(cases_) - len(kept)


def cases(ctx):
    out = []
    for job, etype, state, files in REPO_CASES:
        for name in files:
            if not (ctx.repo / FIXTURES / name).is_file():
                raise FileNotFoundError("fixture missing: %s" % (FIXTURES / name))
        out.append(Case(case_id_from_path("opt_restart/%s.out" % job, "%s.%s" % (etype, state)), "repo",
                        {"error_type": etype, "job": job, "calc_type": "OPT", "scratch": state,
                         "files": list(files)}))
    if ctx.corpus is not None:
        for rel, etype, run, calc_type in CORPUS_CASES:
            for need in (rel, run + ".d12", run + ".sh"):
                if not (ctx.corpus / need).is_file():
                    raise FileNotFoundError("corpus file missing: %s" % need)
            out.append(Case(case_id_from_path(rel, etype), "corpus",
                            {"error_type": etype, "out": rel, "run": run, "calc_type": calc_type}))
    out.sort(key=lambda c: (c.params["error_type"], c.id))
    out, cut = cap_cases(out)
    if cut:
        print("item_21: the cap left out %d case(s); %d kept" % (cut, len(out)))
    ids = [c.id for c in out]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError("duplicate case ids: %s" % ", ".join(dup))
    return out


# ---------------------------------------------------------------- normalization

def mask_stamp(text):
    pattern, token = STAMP
    return pattern.sub(token, text)


def normalize(name, text, ctx):
    return mask_stamp(text)


def artifact_name(rel, job):
    """file.<rel> with the job stem written JOB, the stamp masked and every
    character outside the artifact alphabet made "_"."""
    rel = mask_stamp(rel).replace(job, "JOB").replace("@STAMP@", "STAMP")
    return "file." + re.sub(r"[^A-Za-z0-9._-]", "_", rel)


def parse_commands(stdout):
    """The prepared count, the "submits nothing" line and the printed commands."""
    lines = stdout.splitlines()
    prepared = None
    for ln in lines:
        m = PREPARED_RE.match(ln)
        if m:
            prepared = int(m.group(1))
    commands = []
    if NEXT_HEADER in lines:
        for ln in lines[lines.index(NEXT_HEADER) + 1:]:
            if not ln.startswith("  "):
                break
            commands.append(ln[2:])
    return {"prepared": prepared, "nothing_submitted_line": any(NOTHING_SUBMITTED_WORDS in ln for ln in lines),
            "commands": commands}


# ---------------------------------------------------------------- staging

def _require_read_only(corpus):
    if os.statvfs(str(corpus)).f_flag & os.ST_RDONLY:
        return
    if shutil.which("bwrap"):
        raise RuntimeError("test/ is writable: start corpus runs under `bwrap --dev-bind / / --ro-bind "
                           "<repo>/test <repo>/test --` so a product write into the corpus fails")


def _put(src, dst):
    shutil.copyfile(str(src), str(dst))
    os.utime(str(dst), ns=(MTIME_NS, MTIME_NS))


def _write(dst, text):
    dst.write_text(text, encoding="utf-8")
    os.utime(str(dst), ns=(MTIME_NS, MTIME_NS))


def stage(case, ctx):
    """The failed run's files under <work>/run (and its scratch folder);
    returns (job stem, deck, output)."""
    p = case.params
    run = ctx.workdir / "run"
    run.mkdir()
    if case.source == "corpus":
        _require_read_only(ctx.corpus)
        job = Path(p["run"]).name
        _put(ctx.corpus / (p["run"] + ".d12"), run / (job + ".d12"))
        _put(ctx.corpus / (p["run"] + ".sh"), run / (job + ".sh"))
        _put(ctx.corpus / p["out"], run / (job + ".out"))
    else:
        job = p["job"]
        for name in p["files"]:
            _put(ctx.repo / FIXTURES / name, run / name)
        _write(run / (job + ".sh"), JOB_SCRIPT.format(job=job))
        if p["scratch"] != "none":
            scratch = ctx.workdir / "scratch" / "crys23" / job
            scratch.mkdir(parents=True)
            if p["scratch"] == "present":
                _write(scratch / "OPTINFO.DAT", "staged by golden item 21: the killed run's optimization state\n")
            # the job script's scratch guard records the folder it used (opt_restart.scratch_record)
            _write(run / (".%s.scratch" % job), str(scratch) + "\n")
    return job, run / (job + ".d12"), run / (job + ".out")


SEED = """
import sys
from mace.database.materials import MaterialDatabase
db_path, material, calc_type, deck, work, out, etype = sys.argv[1:]
db = MaterialDatabase(db_path)
db.create_material(material, "X")
cid = db.create_calculation(material_id=material, calc_type=calc_type, input_file=deck, work_dir=work)
db.update_calculation_status(cid, "failed", slurm_job_id="12345", output_file=out, error_type=etype,
                             error_message="staged by golden item 21")
print(cid)
"""


def seed_db(ctx, env, job, deck, out):
    proc = check_child(subprocess.run([sys.executable, "-c", SEED, str(ctx.workdir / "materials.db"), job,
                                       ctx.case.params["calc_type"], str(deck), str(deck.parent), str(out),
                                       ctx.case.params["error_type"]],
                                      env=env, cwd=str(ctx.workdir), stdin=subprocess.DEVNULL, capture_output=True,
                                      text=True, timeout=120), "seeding materials.db")
    if proc.returncode != 0:
        raise RuntimeError("seeding materials.db failed (exit %d): %s" % (proc.returncode, proc.stderr[-1500:]))


# ---------------------------------------------------------------- the child

def child_env(ctx, fake_bin=None, fake_root=None):
    env = dict(ctx.env)
    env["PYTHONPATH"] = str(ctx.repo)
    if fake_bin is not None:
        env["PATH"] = "%s:%s" % (fake_bin, env.get("PATH", ""))
        env["FAKE_SLURM_STATE"] = str(fake_root / "fake_slurm_state.json")
        env["FAKE_SLURM_LOG"] = str(fake_root / "fake_slurm_log.jsonl")
        env["FAKE_SLURM_HOOK_LOG"] = str(fake_root / "fake_slurm_hooks.log")
    return env


def check_mace_file(ctx, env):
    proc = check_child(subprocess.run([sys.executable, "-c", "import mace; print(mace.__file__)"], env=env,
                                      cwd=str(ctx.workdir), stdin=subprocess.DEVNULL, capture_output=True,
                                      text=True, timeout=120), "the mace import check")
    seen = os.path.realpath(proc.stdout.strip())
    repo = os.path.realpath(str(ctx.repo))
    if proc.returncode != 0 or not seen.startswith(repo + os.sep):
        raise RuntimeError("mace was imported from %r, not from %s (exit %d): %s"
                           % (proc.stdout.strip(), repo, proc.returncode, proc.stderr[-1000:]))
    (ctx.workdir / "mace_path.txt").write_text(seen, encoding="utf-8")
    return seen


def snapshot(roots, base):
    """{path relative to base: sha256} of every file under roots."""
    got = {}
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file():
                got[path.relative_to(base).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return got


def written_files(before, after, base, job):
    """files.json and the file.<name> texts."""
    sources = {}
    for rel, digest in sorted(before.items()):
        sources.setdefault(digest, rel)
    entries, texts = [], {}
    for rel in sorted(after):
        if rel in before and before[rel] == after[rel]:
            continue
        entry = {"name": mask_stamp(rel), "status": "changed" if rel in before else "new"}
        src = sources.get(after[rel]) if rel not in before else None
        if src is not None:
            entry["copy_of"] = src
        else:
            data = (base / rel).read_bytes()
            try:
                text = data.decode("utf-8") if len(data) <= TEXT_LIMIT else None
            except UnicodeDecodeError:
                text = None
            if text is None:
                entry["sha256"] = after[rel]
            else:
                art = artifact_name(rel, job)
                if art in texts or art in ("files.json", "commands.json", "slurm_calls.json", "rc.json"):
                    raise RuntimeError("two written files map to the artifact %s" % art)
                entry["artifact"] = art
                texts[art] = text
        entries.append(entry)
    removed = sorted(mask_stamp(rel) for rel in before if rel not in after)
    entries.sort(key=lambda e: e["name"])
    return {"written": entries, "removed": removed}, texts


# ---------------------------------------------------------------- produce

def produce(case, ctx):
    from fake_slurm import FakeSlurm
    fake_root = ctx.workdir / "slurm"
    fake = FakeSlurm(fake_root)
    env = child_env(ctx, fake.bindir, fake_root)
    check_mace_file(ctx, env)
    job, deck, out = stage(case, ctx)
    seed_db(ctx, env, job, deck, out)
    roots = [ctx.workdir / "run", ctx.workdir / "scratch"]
    before = snapshot(roots, ctx.workdir)
    proc = check_child(subprocess.run([sys.executable, str(ctx.repo / "mace_cli"), "recover", "--action",
                                       "recover", "--prepare-only", "--db", "materials.db"],
                                      env=env, cwd=str(ctx.workdir), stdin=subprocess.DEVNULL, capture_output=True,
                                      text=True, timeout=TIMEOUT - 60), "mace recover")
    (ctx.workdir / "child.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    after = snapshot(roots, ctx.workdir)
    files, texts = written_files(before, after, ctx.workdir, job)
    calls = [{"tool": c["tool"], "argv": c["argv"]} for c in fake.calls()]
    if any(c["tool"] == "sbatch" and "--test-only" not in c["argv"] for c in calls):
        raise RuntimeError("mace recover --prepare-only submitted a job: %r" % calls)
    arts = {"files.json": files, "commands.json": parse_commands(proc.stdout), "slurm_calls.json": calls,
            "rc.json": {"rc": proc.returncode}}
    arts.update(texts)
    return arts
