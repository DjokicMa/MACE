"""FIX-P456h part 1, the scheduler rows: with PBS or MACE's local queue MACE reads and names only that scheduler.

* F456-35 / F456-38 (P5-J's live findings 1 and 4; CRT-FIX-P456-fghi m12): with ``[scheduler] backend = "none"``
  or ``"pbs"`` and SLURM's tools on PATH, ``mace site``, ``mace queue status``, ``mace submit`` and the completion
  step ran ``squeue -a -u <user> -h -r -o %i|%T|%j`` (the queue budget), ``scontrol show partition -a -o``
  (``site.partition_limit``), ``scontrol show assoc_mgr users=<user> flags=assoc`` (``site.submit_limit``) and
  printed "MACE: your SLURM submit limit could not be read; ..." (``budget._resolve``). Here SLURM's commands are
  stand-ins that log each call: none may run, and no output names a SLURM limit.
* F456-37 (P5-J finding 4, "the callback runs twice per local-queue job"): a local-queue job whose script runs its
  own completion step (prelude.sh's CALLBACK line, ``manager.py --callback-mode completion``) got a second one from
  the queue's runner (``local._Runner.completion``). One job: one completion step.
* F456-36 (CRT-FIX-P456-fghi M2): ``mace submit`` writes the pools for the cores the job asks for
  (``MACE_NK=8`` for 32 tasks) while the local queue grants fewer (``SLURM_NTASKS=2``); pw.x then stops with
  "invalid number of pools, out of range" (P5-J's dev-node transcript ``local-queue-dev-node/q2``). pw.x needs the
  pools to divide its MPI processes (Quantum ESPRESSO ``Modules/mp_pools.f90``, ``mp_start_pools``: a pool count
  out of 1..nproc, or one that does not divide nproc, is refused), so the script lowers them at run time to the
  largest divisor of ``SLURM_NTASKS`` not above ``MACE_NK`` and says so in the job log.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import test_scheduler_local as L
from test_scheduler_local import _system_bin, queues  # noqa: F401  (fixtures)
from test_scheduler_pbs import VARIANTS, _deck, _pbs_site
from test_submitqe_template import qe_registered, render  # noqa: F401  (fixture)

REPO = L.REPO_ROOT
# SLURM's commands as logging stand-ins (exit 1, as an unreadable accounting): sbatch, squeue and scontrol make
# SLURM "here" for the local queue's login check (an explicit none may run there); sacctmgr, sacct, scancel are
# the other commands MACE runs for SLURM
STAND_INS = ("sbatch", "squeue", "scontrol", "sacctmgr", "sacct", "scancel")
SLURM_SENTENCE = "your SLURM limit could not be read"       # budget.py _limit_unread (said by _resolve)
# `mace queue status` of v1.1.6 (git archive v1.1.6, run 2026-11-20 on the workstation; its SLURM gave no answer)
V116_QUEUE_STATUS = ["Queue budget: 900 - built-in (the limit could not be read)",
                     "Your queued jobs: unknown (squeue failed)", "Held: 0", "Order: depth; sentinel: on"]


def _stand_ins(folder, log, tools=STAND_INS):
    folder.mkdir(parents=True, exist_ok=True)
    for t in tools:
        f = folder / t
        f.write_text(f'#!/bin/sh\necho "{t} $*" >> "{log}"\nexit 1\n')
        f.chmod(0o755)
    return folder


def _calls(log):
    return log.read_text().splitlines() if log.is_file() else []


def _none_env(tmp_path):
    log = tmp_path / "slurm-calls.log"
    env = L._env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 2\n',
                 front=(_stand_ins(tmp_path / "slurm", log),))
    return env, log


# ------------------------------------------------------------------ F456-35, F456-38 under the local queue
@pytest.mark.parametrize("args", [("site",), ("queue", "status"), ("queue", "status", "--json")],
                         ids=["site", "queue-status", "queue-status-json"])
def test_none_reads_no_slurm(tmp_path, queues, args):
    env, log = _none_env(tmp_path)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    r = L._mace(env, *args, cwd=tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert _calls(log) == [], out
    assert SLURM_SENTENCE not in out, out
    if args == ("site",):          # F456-47 N4: mace site names the scheduler, in docs/schedulers.md's words
        assert "  Scheduler:   MACE's local queue: the jobs run on this machine  ([scheduler] backend = \"none\")" \
            in r.stdout.splitlines(), r.stdout
    elif args == ("queue", "status"):
        assert r.stdout.splitlines()[:1] == ["Scheduler: MACE's local queue: the jobs run on this machine"], r.stdout
        assert "Your queued jobs: 0" in r.stdout.splitlines(), r.stdout


def test_none_submit_reads_no_slurm_and_names_no_slurm_limit(tmp_path, queues):
    env, log = _none_env(tmp_path)
    stubs = tmp_path / "stubs"
    L._stub(stubs, "mpirun", "echo stub > fort.9")
    env["PATH"] = f"{stubs}{os.pathsep}{env['PATH']}"
    env["EBROOTCRYSTAL"] = str(tmp_path / "cry")
    clog, mgr = L._manager_stub(tmp_path)
    env["MACE_LOCAL_QUEUE_MANAGER"] = str(mgr)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    d = L._deck_dir(tmp_path, "w")
    r = L._mace(env, "submit", L.GRAPHENE.name, "--yes", cwd=d)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    L._idle(env)
    assert [e["state"] for e in L._jobs(env).values()] == ["COMPLETED"], L._jobs(env)
    assert _calls(log) == [], out
    assert SLURM_SENTENCE not in out, out


# ------------------------------------------------------------------ F456-35, F456-38 under PBS
@pytest.mark.parametrize("variant", VARIANTS)
def test_pbs_submit_reads_no_slurm_and_names_no_slurm_limit(tmp_path, variant):
    fake, env, _ = _pbs_site(tmp_path, variant, extra='[scheduler]\nbackend = "pbs"\n')
    log = tmp_path / "slurm-calls.log"
    env["PATH"] = f"{env['PATH']}{os.pathsep}{_stand_ins(tmp_path / 'slurm', log, STAND_INS[1:])}"
    d = tmp_path / "d"
    _deck(d)
    r = L._mace(env, "submit", "m.d12", cwd=d)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert len(fake.calls("qsub")) == 1, out
    for args in (("site",), ("queue", "status")):
        p = L._mace(env, *args, cwd=d)
        assert p.returncode == 0, p.stdout + p.stderr
        out += p.stdout + p.stderr
    assert _calls(log) == [], out
    assert SLURM_SENTENCE not in out, out
    # F456-47 N1 / N4: both name the scheduler; the queue status counts the job qsub queued (qstat's list)
    assert "  Scheduler:   PBS  ([scheduler] backend = \"pbs\")" in out.splitlines(), out
    assert "Scheduler: PBS" in out.splitlines() and "Your queued jobs: 1" in out.splitlines(), out


def test_slurm_keeps_its_reads(tmp_path):
    """Guard: on SLURM (the stand-ins are the backend) the limit is still asked and the sentence still said."""
    log = tmp_path / "slurm-calls.log"
    env = L._env(tmp_path, front=(_stand_ins(tmp_path / "slurm", log),))
    r = L._mace(env, "queue", "status", cwd=tmp_path)
    assert any(c.startswith("scontrol show assoc_mgr") for c in _calls(log)), (_calls(log), r.stdout + r.stderr)
    # on SLURM the output is v1.1.6's, line for line (no Scheduler line)
    assert r.stdout.splitlines() == V116_QUEUE_STATUS, r.stdout


# ------------------------------------------------------------------ F456-37: one completion step per job
def test_a_job_that_runs_its_own_completion_step_gets_no_second_one(tmp_path, queues):
    env, log = _none_env(tmp_path)
    clog, mgr = L._manager_stub(tmp_path)
    env["MACE_LOCAL_QUEUE_MANAGER"] = str(mgr)          # the runner's completion step: one line per call
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    db = w / "materials.db"
    # prelude.sh's CALLBACK line (local.COMPLETION_ARGS) with the real manager.py, as a MACE job script ends
    from mace.submission.scheduler.local import COMPLETION_ARGS
    call = " ".join([f'"{sys.executable}"', f'"{REPO / "mace" / "queue" / "manager.py"}"', *COMPLETION_ARGS,
                     "--db-path", f'"{db}"'])
    L._script(w / "own.sh", f'export MACE_DB_PATH="{db}"\necho ran\n{call}')
    jid = L._none().submit(["sbatch", "own.sh"], str(w), env=env).job_id
    L._idle(env, timeout=180)
    job = L._jobs(env)[jid]
    assert job["state"] == "COMPLETED", job
    text = Path(job["out"]).read_text(errors="replace")
    assert text.count("=== Queue Manager Callback (completion)") == 1, text[-3000:]
    assert L._completions(clog) == [], text[-3000:]                  # the runner ran none after it
    assert not (Path(env["MACE_LOCAL_QUEUE_DIR"]) / "run" / f"{jid}.completion").exists()
    assert _calls(log) == [], text[-3000:]                            # the step under none reads no SLURM


# ------------------------------------------------------------------ F456-36: the pools at run time
def _pool_lines(job):
    """The job script's lines from the run-start marker to the pw.x launch (both included)."""
    lines = job.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith('touch -d "2 seconds ago" .mace_run_start'))
    end = next(i for i, l in enumerate(lines) if "pw.x -nk" in l)
    baked = [l for l in lines if l.startswith("MACE_NK=")]
    return baked, "\n".join(lines[start:end + 1])


@pytest.mark.parametrize("ntasks,nk,want", [("2", "8", "2"), ("32", "8", "8"), ("12", "8", "6"), ("7", "4", "1"),
                                           ("2", "1", "1")])
def test_pools_fit_the_granted_cores(tmp_path, qe_registered, ntasks, nk, want):
    _, job = render(tmp_path, gen_env={"MACE_QE_NK": nk})
    baked, body = _pool_lines(job)
    assert baked == [f"MACE_NK={nk}"]
    run = tmp_path / "run"
    run.mkdir()
    snippet = "\n".join(['mpirun() { echo "mpirun $*"; }', f"DIR={run}", "JOB=job", f"SLURM_NTASKS={ntasks}",
                         baked[0], body])
    p = subprocess.run(["bash", "-c", snippet], cwd=str(run), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert (run / "job.pwo").read_text().split() == ["mpirun", "-n", ntasks, "pw.x", "-nk", want, "-i", "job.pwi"]
    note = (f"MACE: pw.x runs with {want} pools (-nk), not {nk}: the job has {ntasks} MPI processes "
            "([qe] pools sets the pools)")
    assert p.stdout.splitlines() == ([note] if want != nk else []), p.stdout


# ------------------------------------------------------------------ F456-105: no association query with detection off
ASSOC_TEXT = "lab_a||normal||500|||||\nlab_b||normal||800|||||"      # limits.ASSOC_FORMAT's nine fields


@pytest.mark.parametrize("detect", [False, True], ids=["detection-off", "detection-on"])
def test_the_limit_query_asks_for_accounts_only_where_detection_applies(tmp_path, detect):
    """PX-ACCT stage 2's hand-off (G4, "seen, not changed"): budget.py's limit query called
    site.slurm_associations (``sacctmgr -nP show assoc user=<u> format=account``) whatever [slurm] detect_account
    says. With detection off it asks the association limits only; with detection on (a guard) the limit is read
    as before."""
    from fake_slurm import FakeSlurm
    from test_scheduler_pbs import _env
    fake = FakeSlurm(tmp_path / "fs", {"assoc_text": ASSOC_TEXT})
    env = _env(tmp_path, fake, site_text=f"[slurm]\ndetect_account = {'true' if detect else 'false'}\n")
    r = L._mace(env, "queue", "status", "--json", cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    asked = [" ".join(c["argv"]) for c in fake.calls("sacctmgr")]
    assert any("format=account,partition" in a for a in asked), asked            # the limit query still runs
    if not detect:
        assert not any(a.endswith("format=account") for a in asked), asked


# ------------------------------------------------------------------ F456-104: a plan replays the site's scheduler
def test_a_plan_made_on_a_pbs_site_replays_with_pbs(tmp_path, monkeypatch):
    """PX-ACCT stage 2's hand-off (:22, :50): the workflow route rebuilds the job scripts from a blank Site(), so
    [scheduler] backend and pbs_variant were not replayed and auto chose again where the step was written (here a
    SLURM machine). A plan stores them when set (only then: an auto site's plan is unchanged) and replays them."""
    from fake_slurm import FakeSlurm
    from mace.submission import site
    s = site.Site()
    s.scheduler, s.scheduler_pbs_variant = "pbs", "torque"
    keys = site.plan_site_keys(s)
    assert (keys.get("scheduler_backend"), keys.get("pbs_variant")) == ("pbs", "torque"), keys
    assert site.plan_site_keys(site.Site()) == {}
    fake = FakeSlurm(tmp_path / "fs")
    monkeypatch.setenv("PATH", fake.env["PATH"])
    for k in [k for k in os.environ if k.startswith(("SLURM_", "PBS_", "MACE_SITE"))]:
        monkeypatch.delenv(k)
    lines = site.customize_workflow_text(site.TEMPLATES["scf"].read_text(), keys).split("\n")
    assert any(l.startswith("echo '#PBS -N") for l in lines) and any("ppn=" in l for l in lines), lines[:40]
    assert not any(l.startswith("echo '#SBATCH") for l in lines), lines[:40]
    with pytest.raises(site.SiteConfigError, match="scheduler_backend"):
        site.customize_workflow_text(site.TEMPLATES["scf"].read_text(), {"scheduler_backend": "lsf"})


# ------------------------------------------------------------------ F456-34: the fake PBS answers as the live one
def _qstat_json(fake, *args):
    p = subprocess.run(["qstat", "-f", "-F", "json", "-t", *args], env=fake.env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)["Jobs"]


def test_the_fake_openpbs_answers_in_the_live_recordings_forms(tmp_path):
    """P5-J's hand-off ("Differences from tests/fake_pbs.py's forms"), each checked against the live OpenPBS 23.06.06
    recordings tests/data/pbs/openpbs_qstat_f.json and openpbs_qstat_xf.json (read here, not retyped): an array's
    ``array`` is the string "True"; a subjob's ``array_index`` is a JSON number; a queued subjob has no ``array_id``
    or ``array_index`` and repeats the array's comment; a subjob that ended is X while its array is active (F once the
    array is finished); a job deleted before it ran has no ``Exit_status``."""
    from fake_pbs import FakePbs
    live = json.loads((REPO / "tests" / "data" / "pbs" / "openpbs_qstat_f.json").read_text())["Jobs"]
    live_x = json.loads((REPO / "tests" / "data" / "pbs" / "openpbs_qstat_xf.json").read_text())["Jobs"]
    assert live["1[].head"]["array"] == "True" and live["1[0].head"]["array_index"] == 0
    assert "array_id" not in live["1[1].head"] and "array_index" not in live["1[1].head"]
    assert live["1[1].head"]["comment"] == live["1[].head"]["comment"]
    assert (live_x["6[].head"]["job_state"], live_x["6[0].head"]["job_state"]) == ("B", "X")
    assert live_x["5[0].head"]["job_state"] == "F" and "Exit_status" not in live_x["4.head"]
    fake = FakePbs(tmp_path / "fp")
    d = tmp_path / "w"
    d.mkdir()
    (d / "a.sh").write_text("#!/bin/bash\n#PBS -N a\n#PBS -J 0-1\necho a\n")
    (d / "s.sh").write_text("#!/bin/bash\n#PBS -N s\necho s\n")
    for f in ("a.sh", "s.sh"):
        assert subprocess.run(["qsub", f], cwd=d, env=fake.env, capture_output=True, text=True).returncode == 0
    fake.set_job(1234, job_state="B", comment=live["1[].head"]["comment"], subjobs={"0": {"job_state": "R"}})
    jobs = _qstat_json(fake)
    parent, run, queued = jobs["1234[].srv"], jobs["1234[0].srv"], jobs["1234[1].srv"]
    assert parent["array"] == "True"
    assert run["array_index"] == 0 and run["array_id"] == "1234[].srv"
    assert "array_id" not in queued and "array_index" not in queued and queued["comment"] == parent["comment"]
    env = fake.env
    assert subprocess.run(["qdel", "1234[0].srv", "1235.srv"], env=env).returncode == 0
    jobs = _qstat_json(fake, "-x")
    assert jobs["1234[0].srv"]["job_state"] == "X", jobs["1234[0].srv"]          # the array is still active
    assert jobs["1235.srv"]["job_state"] == "F" and "Exit_status" not in jobs["1235.srv"], jobs["1235.srv"]
    assert subprocess.run(["qdel", "1234[1].srv"], env=env).returncode == 0
    jobs = _qstat_json(fake, "-x")
    assert [jobs[j]["job_state"] for j in ("1234[].srv", "1234[0].srv", "1234[1].srv")] == ["F", "F", "F"], jobs


# ------------------------------------------------------------------ F456-134 (FIX-P3r A7): one rule, three places
def test_mace_submit_asks_one_rule_whether_a_target_holds_only_another_codes_inputs():
    """REVIEW-FIX-P3-ab A7: mace_cli wrote out the "the target holds only another code's inputs" test three times
    (the node-features exclusion, the --track route, the plain route); one helper answers all three. The behavior is
    the subprocess cases' of tests/test_submit_code_inputs.py and test_fix_p3a_queue_site.py."""
    text = (REPO / "mace_cli").read_text()
    calls = text.count("other_code_inputs_only(target)") - text.count("def other_code_inputs_only(target)")
    assert calls == 3, calls
    assert text.count("f.endswith(('.d12', '.d3')) and os.path.isfile(os.path.join(target, f))") == 1


# ------------------------------------------------------------------ F456-47 N2: mace recover follows the scheduler
# v1.1.6's lines (mace/recovery/recovery.py:444-459 next_command, resubmit.py:516-526 preview, recovery.py:1475-1477
# NOTHING_SUBMITTED, read at the tag v1.1.6): on SLURM every one stays byte for byte
V116_NOTHING_SUBMITTED = ("mace recover --prepare-only prepares fixed inputs and job scripts; it submits nothing. "
                          "Submit them with mace submit (sbatch for a bumped job script), or let the queue "
                          "manager resubmit tracked runs.")


def _site_backend(tmp_path, monkeypatch, backend):
    f = tmp_path / "site-n2.toml"
    f.write_text(f'[scheduler]\nbackend = "{backend}"\n' if backend else "")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(f))


# each case's site file names the scheduler it is about (common §5.3 b): an empty one left the SLURM case to `auto`,
# which takes MACE's local queue on a machine where its folder can be made (MACE_TEST_LOCAL_QUEUE=1)
@pytest.mark.parametrize("backend", ["slurm", "pbs", "none"], ids=["slurm", "pbs", "none"])
def test_recover_names_the_sites_scheduler(tmp_path, monkeypatch, capsys, backend):
    from mace.recovery import recovery, resubmit
    _site_backend(tmp_path, monkeypatch, backend)
    w = tmp_path / "w x"
    entry = {"work_dir": str(w), "fixed_input_file": w / "a.d12", "fixed_job_script": w / "a_recovery_1.sh"}
    reused = "   (the existing job script, reused)"
    want = {"slurm": (f"cd '{w}' && sbatch a_recovery_1.sh", f"cd '{w}' && sbatch a.sh{reused}", V116_NOTHING_SUBMITTED),
            "pbs": (f"cd '{w}' && qsub a_recovery_1.sh", f"cd '{w}' && qsub a.sh{reused}",
                    V116_NOTHING_SUBMITTED.replace("(sbatch for", "(qsub for")),
            "none": (f"cd '{w}' && mace recover   (queues the prepared a_recovery_1.sh on this machine: MACE's "
                     "local queue)",
                     f"mace recover would queue a.sh on this machine (MACE's local queue, in '{w}'){reused}",
                     V116_NOTHING_SUBMITTED.replace("(sbatch for a bumped job script)",
                                                    "(mace recover queues a bumped job script)"))}[backend]
    assert recovery.ErrorRecoveryEngine.next_command(entry) == want[0]          # --prepare-only
    assert resubmit.queue_command(w, "a.sh", reused) == want[1]                 # --dry-run
    recovery.print_next_steps([entry])
    assert capsys.readouterr().out.splitlines() == [want[2], "Next, submit the prepared recovery files:",
                                                     f"  {want[0]}"]


def test_recover_reads_the_queue_of_the_sites_scheduler(tmp_path, queues):
    """`mace recover`'s check that a job is not queued twice read ``squeue`` whatever the scheduler: under the local
    queue it reads the queue's own list (here a held job), and no SLURM command runs."""
    env, log = _none_env(tmp_path)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    L._script(w / "held.sh", "echo never")
    jid = L._none().submit(["sbatch", "--hold", "held.sh"], str(w), env=env).job_id
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); from mace.recovery.resubmit import queue_rows; "
            "print(json.dumps(queue_rows()))")
    p = subprocess.run([sys.executable, "-c", code, str(REPO)], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    rows = json.loads(p.stdout)
    assert [(r["id"], r["name"], r["state"]) for r in rows] == [(jid, "held", "PENDING")], rows
    assert _calls(log) == []
    L._local().cancel([jid], env)


@pytest.mark.parametrize("backend", ["pbs", "none"])
def test_mace_recover_dry_run_through_mace_cli_names_the_sites_scheduler(tmp_path, backend):
    """The same rule through `mace_cli recover --dry-run` on a QE row (tests/test_codes_qe_recovery.py's failed SCF,
    its existing job script reused): the line names qsub on PBS, and on the local queue says recover queues it."""
    import test_codes_qe_recovery as Q
    from fake_slurm import FakeSlurm
    renders = tmp_path / "render"
    job_sh = {"diamond_sp": Q.render_job_sh(renders, sorted((Q.GOLDEN / "diamond_sp").iterdir()), "job.pwi")[0]}
    work, db, calc_id = Q._failed_scf(tmp_path, job_sh)
    site_file = tmp_path / "site.toml"
    site_file.write_text(site_file.read_text() + f'\n[scheduler]\nbackend = "{backend}"\n')
    out = Q.recover_cli(tmp_path, work, FakeSlurm(tmp_path / "fs1"), "--dry-run")
    reused = "   (the existing job script, reused)"
    want = {"pbs": f"    would run: cd {work} && qsub job.sh{reused}",
            "none": f"    mace recover would queue job.sh on this machine (MACE's local queue, in {work}){reused}"}[backend]
    assert want in out.splitlines(), out[-3000:]
    assert "sbatch" not in out, out[-3000:]


# ------------------------------------------------------------------ F456-64: the accounting question has an age bound
def _age_row(db, calc_id, days):
    import sqlite3
    from datetime import datetime, timedelta
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET completed_at = ? WHERE calc_id = ?",
                     ((datetime.now() - timedelta(days=days)).isoformat(), calc_id))


@pytest.mark.parametrize("setting,days,bounded", [(None, 5, True), (None, 1, False), (7, 5, False), (2, 5, True)],
                         ids=["default-3-five-days", "default-3-one-day", "seven-five-days", "two-five-days"])
def test_a_row_accounting_never_learns_is_asked_until_the_age_bound(tmp_path, setting, days, bounded):
    """FIX-P3r-a A3's accepted cost (CRT-P1-decisions.md 2026-11-16 22:09Z ruling): a row left UNKNOWN_END whose job
    SLURM's accounting has no record of (sacct prints nothing) was asked at every sweep for good. [queue]
    accounting_max_age_days (default 3) bounds it: past the bound the row records NOT_IN_ACCOUNTING and is not
    asked again; within it, as before (test_fix_p3a_queue_site.py's empty-answer case)."""
    import test_fix_p3a_queue_site as P
    work, db, calc_id, fake = P._unknown_end(tmp_path)
    if setting is not None:
        (tmp_path / "xdg" / "mace").mkdir(parents=True, exist_ok=True)
        (tmp_path / "xdg" / "mace" / "site.toml").write_text(f"[queue]\naccounting_max_age_days = {setting}\n")
    _age_row(db, calc_id, days)
    fake.update(records=[], sacct={})
    P._sweep(tmp_path, fake, db, work)
    settings = json.loads(P._row(db, calc_id)["settings_json"])
    asked = P._asked(fake, "5001")
    P._sweep(tmp_path, fake, db, work)
    if bounded:
        assert settings["accounting_state"] == "NOT_IN_ACCOUNTING", settings
        assert "accounting_max_age_days" in settings["accounting_note"], settings
        assert P._asked(fake, "5001") == asked                               # not asked again
    else:
        assert "accounting_state" not in settings, settings
        assert P._asked(fake, "5001") == asked + ["5001"]                    # asked again, as before


@pytest.mark.parametrize("value", ["0", "-1"])
def test_the_age_bound_refuses_zero_and_less(tmp_path, value):
    env = L._env(tmp_path)
    p = L._mace(env, "site", "set", "queue.accounting_max_age_days", value, cwd=tmp_path)
    out = p.stdout + p.stderr
    assert p.returncode != 0, out
    assert "[queue] accounting_max_age_days is not a valid number of days above 0 (at most 3650)" in out, out
    p = L._mace(env, "site", "set", "queue.accounting_max_age_days", "10", cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    p = L._mace(env, "site", cwd=tmp_path)
    assert any("accounting_max_age_days = 10" in l for l in p.stdout.splitlines()), p.stdout


@pytest.mark.parametrize("key,good,bad,sentence,word", [
    ("accounting_max_age_days", "10", "0", "[queue] accounting_max_age_days is not a valid number of days above 0 "
     "(at most 3650)", "accounting_max_age_days is a number of days, not 'soon'"),
    ("followup_share", "0.5", "2", "[queue] followup_share is not a valid number from 0 to 1",
     "followup_share is a number, not 'soon'")])
def test_mace_site_set_takes_the_queue_numbers(tmp_path, key, good, bad, sentence, word):
    """`mace site set queue.<key> <number>` wrote a TOML string, which site.load refuses: [queue] followup_share
    could not be set from the command line (nor in GUI Settings, which runs the same parser). A number is written as
    a number; a value site.load does not allow is refused with that key's own sentence, and nothing is written."""
    env = L._env(tmp_path)
    site_file = Path(env["MACE_SITE_CONFIG"])
    p = L._mace(env, "site", "set", f"queue.{key}", good, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    import tomllib
    assert tomllib.loads(site_file.read_text())["queue"][key] == (float(good) if "." in good else int(good))
    written = site_file.read_text()
    for value, text in ((bad, sentence), ("soon", word)):
        p = L._mace(env, "site", "set", f"queue.{key}", value, cwd=tmp_path)
        assert p.returncode != 0 and text in p.stdout + p.stderr, p.stdout + p.stderr
        assert site_file.read_text() == written                     # nothing written


@pytest.mark.parametrize("key,value", [("followup_share", "0.5"), ("followup_share", "0.25"),
                                       ("followup_share", "1.0"), ("accounting_max_age_days", "3.5")])
def test_a_number_round_trips_through_the_site_file(tmp_path, key, value):
    """Written, read back by site.load, written again: the file's bytes are stable on the second write."""
    env = L._env(tmp_path)
    site_file = Path(env["MACE_SITE_CONFIG"])
    for _ in range(2):
        p = L._mace(env, "site", "set", f"queue.{key}", value, cwd=tmp_path)
        assert p.returncode == 0, p.stdout + p.stderr
        if _ == 0:
            first = site_file.read_bytes()
    assert site_file.read_bytes() == first
    from mace.submission import site
    attr = {"followup_share": "queue_followup_share", "accounting_max_age_days": "queue_accounting_max_age_days"}[key]
    assert getattr(site.load({**env}), attr) == float(value)
    assert f"{key} = {value}\n" in site_file.read_text()


def test_an_exponent_never_reaches_the_file(tmp_path):
    env = L._env(tmp_path)
    p = L._mace(env, "site", "set", "queue.followup_share", "1e-5", cwd=tmp_path)
    assert p.returncode != 0 and "followup_share is a number, not '1e-5'" in p.stdout + p.stderr, p.stdout + p.stderr


def test_an_old_string_value_is_replaced_by_the_number(tmp_path):
    """A file whose [queue] followup_share is the string "0.5" (an older build's or a hand edit): site.load refuses
    it as before; `mace site set` writes the number over it."""
    env = L._env(tmp_path)
    site_file = Path(env["MACE_SITE_CONFIG"])
    site_file.write_text('[queue]\nfollowup_share = "0.5"\n')
    p = L._mace(env, "site", cwd=tmp_path)
    assert "[queue] followup_share is not a valid number from 0 to 1: '0.5'" in p.stdout + p.stderr, p.stdout
    p = L._mace(env, "site", "set", "queue.followup_share", "0.5", cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert site_file.read_text() == "[queue]\nfollowup_share = 0.5\n"


# ------------------------------------------------------------------ h1b item 2: crystal.py's squeue read off SLURM
def test_a_tracked_input_still_queued_on_pbs_is_read_from_pbs(tmp_path):
    """A second tracked `mace submit --track job.pwi` whose first job is still queued: on PBS the queue is read
    through the scheduler interface (qstat), never squeue (`submission/crystal.py` read squeue whatever the
    backend; with no squeue it refused "squeue could not be read"); once the job left, the row is taken over."""
    import sqlite3
    from test_submit_code_inputs import golden_pwi
    fake, env, _ = _pbs_site(tmp_path, "openpbs", extra='[scheduler]\nbackend = "pbs"\n')
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    log = tmp_path / "slurm-calls.log"
    env["PATH"] = f"{env['PATH']}{os.pathsep}{_stand_ins(tmp_path / 'slurm', log, STAND_INS[1:])}"
    inp = golden_pwi(tmp_path / "w")
    first = L._mace(env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-3000:]
    with sqlite3.connect(str(inp.parent / "materials.db")) as conn:
        calc_id, job_id = conn.execute("SELECT calc_id, slurm_job_id FROM calculations").fetchone()
    again = L._mace(env, "submit", "--track", "job.pwi", cwd=inp.parent)
    out = again.stdout + again.stderr
    assert again.returncode == 2, out
    assert (f"job.pwi is recorded as job {job_id} ({calc_id}), still in the queue: let it end, or cancel it, "
            f"before submitting it again") in out, out
    assert len(fake.calls("qsub")) == 1 and _calls(log) == [], out
    fake.update(jobs={})
    later = L._mace(env, "submit", "--track", "job.pwi", cwd=inp.parent)
    assert later.returncode == 0, later.stdout[-2000:] + later.stderr[-3000:]
    assert f"taking over {calc_id}" in later.stdout and len(fake.calls("qsub")) == 2 and _calls(log) == []

# ------------------------------------------------------------------ F456-47 N5: --exclude-nodes never drops a name
@pytest.mark.parametrize("where", ["msu", "elsewhere"])
def test_exclude_nodes_passes_every_name_on_with_one_warning(tmp_path, where):
    """P5-DOC N5, question 24 "b" (Marcus, round 206): `mace submit --exclude-nodes n1` on MSU HPCC wrote no
    exclusion at all (1.1.6 dropped a name not of the letters-dash-digits form without a word; the golden
    submit_walltime_exclude pinned that). Every name is passed on to the scheduler as typed, and one warning names
    those MACE does not recognize; a character no node name has (the job script line cannot hold it) is refused,
    nothing written."""
    from fake_slurm import FakeSlurm
    from test_array_default_path_golden import _env as msu_env
    from test_scheduler_pbs import _env
    fake = FakeSlurm(tmp_path / "fs")
    env = msu_env(tmp_path, fake) if where == "msu" else _env(tmp_path, fake)
    odd = "n1" if where == "msu" else "_n1"          # not recognized here (MSU: letters-digits; else host names)
    d = tmp_path / "d"
    _deck(d)
    r = L._mace(env, "submit", "--nosubmit", "--exclude-nodes", f"{odd},amr-042,amr-043", "m.d12", cwd=d)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert f"#SBATCH --exclude=amr-[042-043],{odd}" in (d / "m.sh").read_text().splitlines(), (d / "m.sh").read_text()
    warn = [l for l in out.splitlines() if "Warning: --exclude-nodes:" in l]
    assert len(warn) == 1 and f"'{odd}'" in warn[0] and warn[0].endswith("passed on to the scheduler as typed"), out
    _deck(d, "k")
    r = L._mace(env, "submit", "--nosubmit", "--exclude-nodes", "amr-042", "k.d12", cwd=d)
    assert r.returncode == 0 and "Warning: --exclude-nodes" not in r.stdout + r.stderr
    _deck(d, "j")
    r = L._mace(env, "submit", "--nosubmit", "--exclude-nodes", "n1,bad name;x", "j.d12", cwd=d)
    out = r.stdout + r.stderr
    assert r.returncode == 2, out
    # FIX2-P456c (RF456-R2-3; 5.3 (a)): the refusal names the characters Marcus accepted refusing (round 209 item 13)
    assert ("Error: --exclude-nodes: 'bad name;x' is not a node name: a space, a quote, ';' or a control character "
            "cannot be in one; nothing was submitted.") in out, out
    assert not (d / "j.sh").exists()



def listed_exclude_value(text, msu=True):
    """The listed change F456-47-N5-exclude-nodes: the --exclude value of a typed node list and the names the
    one warning names (``msu``: MSU HPCC's node-name form applies)."""
    from mace.utils.node_exclusion import NodeExclusionManager
    manager = NodeExclusionManager()
    manager._msu = msu
    unknown = []
    value = manager.exclude_string_from_node_list(text, warn=lambda line: None, unknown=unknown)
    return {"exclude": value, "warned": unknown}


# ------------------------------------------------------------------ R456-C-4: mace update counts the scheduler's own jobs
def test_update_warning_counts_the_pbs_queue(tmp_path, monkeypatch):
    """R456-C-4: `mace update`'s warning about queued jobs (their completion callbacks run the updated checkout)
    counted only squeue's lines: on PBS it said nothing of two jobs in qstat's list. It counts the jobs of the
    scheduler in use and names it; SLURM's sentence is as before (tests/test_update.py::test_queue_warning)."""
    from pathlib import Path as P
    from mace import update as U
    fake, env, _ = _pbs_site(tmp_path, "openpbs", extra='[scheduler]\nbackend = "pbs"\n')
    fake.set_job(950, Job_Name="a", Job_Owner="tester@h", job_state="R")
    fake.set_job(951, Job_Name="b", Job_Owner="tester@h", job_state="Q")
    log = tmp_path / "slurm-calls.log"
    env["PATH"] = f"{env['PATH']}{os.pathsep}{_stand_ins(tmp_path / 'slurm', log, STAND_INS[1:])}"
    for k in [k for k in os.environ if k.startswith(("MACE_SITE", "SLURM_", "PBS_"))]:
        monkeypatch.delenv(k)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    w = U.busy_warnings(P("/x/MACE"), counts=U.busy_counts(gui=False))
    assert w[:1] == ["Warning: 2 job(s) of yours are in the queue (1 running, 1 waiting; scheduler: PBS). Their "
                     "completion callbacks run the code in /x/MACE: update between batches when you can."], w
    assert _calls(log) == []


# ------------------------------------------------------------------ h1b item 1: the Account line under the local queue
def test_the_account_line_under_the_local_queue_names_no_slurm_account(tmp_path, queues):
    """`mace site` (and the label GUI Submit, the planner and -i show, site.account_label) said "(your SLURM default
    account)" under `[scheduler] backend = "none"`, where MACE's local queue runs the jobs and charges no account."""
    env, log = _none_env(tmp_path)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    r = L._mace(env, "site", cwd=tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    acct = [l for l in r.stdout.splitlines() if l.startswith("  Account:")]
    assert acct and acct[0].startswith("  Account:     (none: MACE's local queue uses no account)"), out
    assert "SLURM default account" not in out and _calls(log) == [], out
    from mace.submission import site
    conf = site.Site()
    conf.scheduler = "none"
    assert site.account_label("lab_q", conf, env) == "lab_q (not used by MACE's local queue)"
