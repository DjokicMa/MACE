"""The list of trusted databases (mace/queue/trust.py) never stops a user in their own folders: each way to start work,
from a fresh account to the job that MACE submits by itself after the first one ended.

Every start is the command (or the GUI, or MCP) a user runs, with the real list in HOME's config folder and no terminal
to ask in; the first job is its whole job script, run as the node runs it: a login bash, a HOME and a folder of its
own. Fake SLURM, and a stand-in for the CRYSTAL program."""
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from array_helpers import job_submit
from conftest import REPO_ROOT
from queue_budget_helpers import _mace, rows, sbatch_calls, setup

DATA = REPO_ROOT / "tests" / "data" / "cry_kw1" / "crystal23"
DECK, DONE = DATA / "dia_pbe_opt_p0.d12", DATA / "gate_ii_dia3_fulloptg.out"       # an OPT and a finished one
KILLED = " CRYSTAL23\n BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES\n EXIT STRING: Killed (signal 9)\n KILLED BY SIGNAL: 9\n"
SAID = ("does not continue", "Allow it?", "its own templates", "does not run ")


class Account:
    """A user with an empty HOME, a cluster, and a folder with one CRYSTAL input."""

    def __init__(self, tmp, fake=None, env=None):
        self.tmp = tmp
        if env is None:
            fake, env = setup(tmp)
        self.fake, self.home = fake, tmp / "home"
        self.env = {k: v for k, v in env.items() if k not in ("MACE_QUEUE_STATE_DIR", "MACE_CONFIG_DIR", "XDG_CONFIG_HOME",
                                                              "XDG_CACHE_HOME", "XDG_DATA_HOME", "MACE_HOME", "PYTHONPATH")}
        self.env["HOME"] = str(self.home)
        self.home.mkdir(exist_ok=True)
        self.said = ""

    def folder(self, name="proj"):
        root = self.tmp / name
        root.mkdir(parents=True)
        shutil.copy(DECK, root / "dia.d12")
        return root

    def mace(self, cwd, *args, stdin="", ok=True):
        p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], cwd=str(cwd), env=self.env,
                           input=stdin, capture_output=True, text=True, timeout=600)
        self.said += p.stdout + p.stderr
        assert not ok or p.returncode == 0, p.stdout + p.stderr
        return p

    def job(self, output=None):
        """The last job submitted runs its script to the end."""
        call = sbatch_calls(self.fake)[-1]
        rec = [r for r in self.fake.records() if r["state"] in ("PENDING", "RUNNING")][-1]
        self.fake.remove_record(rec["id"])
        self.fake.update(sacct={rec["id"]: [[rec["id"], "COMPLETED", "2026-10-14T12:00:00"]]})
        out, stubs = self.tmp / "out", self.tmp / "stubs"
        out.write_text(output or DONE.read_text())
        stubs.mkdir(exist_ok=True)
        for name, body in (("mpirun", f"cat '{out}'; echo wavefunction > fort.9"), ("python", f"exec '{sys.executable}' \"$@\"")):
            (stubs / name).write_text(f"#!/bin/bash\n{body}\n")
            (stubs / name).chmod(0o755)
        path = ":".join([str(stubs)] + [d for d in self.env["PATH"].split(":") if not (Path(d) / "mace_cli").exists()])
        (self.home / ".bash_profile").write_text(f"module() {{ :; }}\nexport PATH='{path}'\n")
        (self.tmp / "scr").mkdir(exist_ok=True)
        cwd = Path(call["cwd"])
        r = subprocess.run(["bash", "--login", str(cwd / call["argv"][-1])], cwd=str(cwd), capture_output=True, text=True,
                           timeout=600, env=dict(self.env, SLURM_SUBMIT_DIR=str(cwd), SLURM_NTASKS="1", SLURM_JOB_ID=rec["id"],
                                                 EBROOTCRYSTAL=str(self.tmp), SCRATCH=str(self.tmp / "scr"),
                                                 USER="mace_no_such_user_zz"))
        self.said += r.stdout + r.stderr
        return r.stdout + r.stderr

    def goes_on(self, *dbs, first="OPT", then="SP", jobs=2, output=None):
        """The first job ends, and MACE submits the next one by itself, with nothing asked or said on the way."""
        assert len(sbatch_calls(self.fake)) == jobs - 1, self.said
        log = self.job(output)
        got = {(r["calc_type"], r["status"]) for db in dbs if db.exists() for r in rows(db).values()}
        assert len(sbatch_calls(self.fake)) == jobs and (then, "submitted") in got, (got, log)
        assert (first, "completed") in got or output, (got, log)
        assert not [s for s in SAID if s in self.said], self.said


@pytest.fixture
def user(tmp_path):
    return Account(tmp_path)


def context_db(root):
    db, = root.glob(".mace_context_*/materials.db")
    return db


SPEC = {"version": 1, "inputs": {"type": "d12", "files": ["dia.d12"]}, "template": "opt_sp"}


def plan(user, root):
    (root / "spec.json").write_text(json.dumps(SPEC))
    return json.loads(user.mace(root, "workflow", "--spec", "spec.json", "--write-plan", "--json").stdout)


def test_submit_progress(user):
    root = user.folder()
    user.mace(root, "submit", "--progress", "opt_sp", "dia.d12")
    user.goes_on(context_db(root))


def test_a_workflow_file_and_its_launch_command(user):
    root = user.folder()
    user.mace(root, *plan(user, root)["launch"][1:])
    user.goes_on(context_db(root))


@pytest.mark.parametrize("mode,beside", [("isolated", False), ("hybrid", False), ("shared", False),
                                         ("isolated", True), ("hybrid", True), ("shared", True)])
def test_a_saved_plan_in_each_isolation_mode(user, mode, beside):
    root = user.folder()
    if beside:
        shutil.copy(DECK, root / "before.d12")
        user.mace(root, "submit", "before.d12")
        user.job()
    made = plan(user, root)
    file = Path(made["plan_file"])
    file.write_text(json.dumps(dict(json.loads(file.read_text()), isolation_mode=mode)))
    user.mace(root, "workflow", "--execute", str(file))
    # (shared: the first job's end is recorded in a database of the workflow's own, as before)
    user.goes_on(root / "materials.db", root / f".mace_context_{made['workflow_id']}" / "materials.db", jobs=3 if beside else 2)


def test_the_interactive_planner(user):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    root = user.folder()
    (root / "dia.d12").unlink()
    shutil.copy(REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif", root / "dia.cif")
    user.mace(root, "workflow", "--interactive", stdin="\n".join(["", "", "9", "OPT", "SP", "done"] + ["y"] + [""] * 12) + "\n")
    user.goes_on(next(iter(root.glob(".mace_context_*/materials.db")), root / "materials.db"))


def test_a_folder_reached_through_a_link(user):
    root = user.folder("real/proj")
    (user.tmp / "link").symlink_to(user.tmp / "real")
    there = user.tmp / "link" / "proj"
    user.mace(there, "submit", "--progress", "opt_sp", "dia.d12")
    user.goes_on(context_db(root))
    assert "Allow" not in user.mace(root, "queue", "status").stdout


def test_a_tracked_job_that_fails_is_submitted_again(user):
    root = user.folder()
    user.mace(root, "submit", "--track", "dia.d12")
    user.goes_on(root / "materials.db", then="OPT", output=KILLED)


def test_mcps_submit(user):
    root = user.folder()
    said = job_submit(root, user.env, paths=[str(root / "dia.d12")], progress="opt_sp", confirm=True)
    user.said += said
    assert '"id": 2' in said or '"id":2' in said, said
    user.goes_on(context_db(root))


def test_the_guis_workflow_builder_after_its_preview(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests" / "gui"))
    import submit_util as SU
    import test_workflow_builder_api as builder
    s = SU.Served(tmp_path, MACE_SITE_CONFIG="none")
    try:
        user = Account(tmp_path, s.fake, s.env)
        user.env.update(XDG_CONFIG_HOME=str(tmp_path / "xdg"))        # (where the harness keeps the server's own settings)
        shutil.copytree(REPO_ROOT / "tests" / "data" / "existing_calcs", s.root / "p", ignore=shutil.ignore_patterns("*.out"))
        draft = {"inputs": {"type": "d12", "files": ["p/fresh_opt.d12"]}, "label": "x", "template": "opt_sp",
                 "sequence": ["OPT", "SP"], "steps": {}, "execution": {}}
        for later in (0, 1):                    # the second time beside the first one's files
            st, prev = builder._preview(s, draft)
            assert st == 200 and prev["code"] == 0 and [x["step"] for x in prev["projected"]] == ["SP_2"], prev
            assert not [w for w in prev["warnings"] if "templates" in w or "trust" in w], prev["warnings"]
            st, res = builder._run(s, prev["preview_id"])
            assert st == 200 and res["code"] == 0, res
            user.said += res["log"]
            db = s.root / "p" / f".mace_context_{res['workflow_id']}" / "materials.db"
            user.goes_on(db, jobs=2 + 2 * later)
            for r in s.fake.records():
                s.fake.remove_record(r["id"])
            with sqlite3.connect(db) as c:
                c.execute("UPDATE calculations SET status='completed'")
            c.close()
    finally:
        s.stop()


def test_a_running_workflow_of_the_preview_release_goes_on(user):
    """v1.2.0-preview kept its registry of active workflows, and no list."""
    root = user.folder()
    user.mace(root, "submit", "--progress", "opt_sp", "dia.d12")
    lists = [p for p in user.home.rglob("trusted_databases.json")]
    assert len(lists) == 1 and list(user.home.rglob("active_workflows.json"))
    lists[0].unlink()
    user.goes_on(context_db(root))
