"""Workflow folders and specs written by MACE 1.1.6, resumed and re-checked by the current code.

A user upgrades MACE in place while a workflow runs. The current engine then reads a folder 1.1.6
wrote: the plan, the spec copy, a CIF start's step configs, the step folders with their decks and job
scripts, `workflow_scripts/` and the context database `.mace_context_<wid>/materials.db`. This test
unpacks 26 such folders (the 9 templates from a deck and from a CIF, plus the 8 multi-step templates
after 1.1.6's own callback completed the OPT; material diamond, from examples/suite) and checks that

  * `mace workflow --status` reads them;
  * one completion callback per submitted row, run by the current queue manager with the 1.1.6 job
    script's own command line, advances them the same way (the new rows' types are the literal
    EXPECTED table below, derived on the unchanged tree) and in the folders the engine names;
  * the GUI's "run again" (clone, then the builder's check) and `mace workflow --spec` on the folder's
    own 1.1.6 spec copy still accept the spec;
  * 1.1.6-valid specs that use every step key and every kind of override are still accepted and
    resolved to the same steps (`specs/expected.json`).

The fixtures are `tests/data/workflow_116/fixtures.tar.xz` (deterministic: sorted members, mtime 0,
uid/gid 0, xz preset 9) with the text `INDEX.json` (each member's path, size and sha256, rebuilt from
the archive by a test). Paths are tokens: @ROOT@ (the unpack folder), @HOME@, @MACE_HOME@ (the install,
which an in-place upgrade never moves) and @PY@ (the generating interpreter). The job scripts' trailing
cksum marker is re-stamped after the substitution, as a user who upgrades never changes those paths.

Regenerating is a deliberate fixture update (new INDEX.json and EXPECTED in one commit), never part of
a test run: every regeneration writes new workflow ids and stamps.

    python tests/test_workflow_116_resume.py --regen --mace-116 <worktree at v1.1.6> --work <folder>
"""
import hashlib
import io
import json
import lzma
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from corpus_golden.run import _FIXED_ENV, _WORK_DIRS  # noqa: E402  (read-only reuse of the harness's child env)
from fake_modules import FakeModules  # noqa: E402
from fake_slurm import FakeSlurm  # noqa: E402
from queue_budget_helpers import own  # noqa: E402

DATA = HERE / "data" / "workflow_116"
ARCHIVE = DATA / "fixtures.tar.xz"
INDEX = DATA / "INDEX.json"
SPECS = DATA / "specs"
SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"

TEMPLATES = ("basic_opt", "charge_analysis", "combined_analysis", "complete", "double_opt",
             "full_electronic", "opt_sp", "opt_sp_freq", "transport_analysis")
STARTS = ("d12", "cif")
OTHER_HOST = "login1.cluster.example.edu"
PARTITIONS = ("PartitionName=short AllowAccounts=ALL MaxTime=2-00:00:00 State=UP Default=YES\n"
              "PartitionName=long AllowAccounts=ALL MaxTime=14-00:00:00 State=UP\n")
ASSOC_MGR = ("ClusterName=c Account=grp_x UserName=tester(5) Partition= Priority=0 ID=2\n"
             "    ParentAccount= Lineage=/grp_x/0-tester/ DefAssoc=Yes\n"
             "    MaxJobs=100(0) MaxJobsAccrue= MaxSubmitJobs=200(3) MaxWallPJ=\n")
STANDIN_F9 = b"MACE golden stand-in wavefunction\n"
SCF_TYPES = ("OPT", "SP", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF")
D3_TYPES = ("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS")
WORKFLOW_FOLDER_NAMES = ("materials.db", "workflow_outputs", "workflow_configs", "workflow_scripts",
                         "workflow_inputs")
# nothing of the generating machine may stay in a fixture (the bare word "scratch" is legitimate: the job
# scripts' $scratch and /mnt/scratch/$USER)
LEAK_WORDS = ("/home/", "mace-claude-scratch", "g5c-gen", "marcus", "iscsi", "anaconda")
BAD_OUTPUT = re.compile(r"Traceback|Unsupported property calculation type|CRITICAL|No workflow plan")
MARKER = "# MACE-generated; cksum of the lines above: "

# The calculation types the new rows have after one callback round (the OPT of a `launched` fixture,
# or the submitted rows of an `advanced` one completes). Derived by the trial on the unchanged tree
# (product code = 1.1.7 base bbf7f2de); the plan's workflow_sequence decides, so a re-typed or
# re-numbered step changes it. transport_analysis|d12|advanced has one new DOSS row on purpose: diamond's
# SP stand-in ended with locked spins (SPINLOCK) and no BAND/DOSS or OPT of the workflow has a trustworthy
# E_F, so the engine adds a DOSS step first and TRANSPORT waits for it (P6-W, B17); the other D3 steps do
# not need a Fermi energy. (Cross-check against P0-G5b's callbacks.json: see the handoff.)
EXPECTED = {
    "basic_opt|d12|launched": [],
    "basic_opt|cif|launched": [],
    "charge_analysis|d12|launched": ["SP"],
    "charge_analysis|cif|launched": ["SP"],
    "charge_analysis|d12|advanced": ["CHARGE+POTENTIAL"],
    "combined_analysis|d12|launched": ["SP"],
    "combined_analysis|cif|launched": ["SP"],
    "combined_analysis|d12|advanced": ["BAND", "DOSS"],
    "complete|d12|launched": ["FREQ", "SP"],
    "complete|cif|launched": ["FREQ", "SP"],
    "complete|d12|advanced": ["BAND", "DOSS"],
    "double_opt|d12|launched": ["OPT2"],
    "double_opt|cif|launched": ["OPT2"],
    "double_opt|d12|advanced": ["SP"],
    "full_electronic|d12|launched": ["SP"],
    "full_electronic|cif|launched": ["SP"],
    "full_electronic|d12|advanced": ["BAND", "DOSS"],
    "opt_sp|d12|launched": ["SP"],
    "opt_sp|cif|launched": ["SP"],
    "opt_sp|d12|advanced": [],
    "opt_sp_freq|d12|launched": ["FREQ", "SP"],
    "opt_sp_freq|cif|launched": ["FREQ", "SP"],
    "opt_sp_freq|d12|advanced": [],
    "transport_analysis|d12|launched": ["SP"],
    "transport_analysis|cif|launched": ["SP"],
    "transport_analysis|d12|advanced": ["DOSS"],
}


# ---------------------------------------------------------------- shared helpers (test and generator)

def ancestor_guard(path):
    """FIX-W3c's walk-up: manager._detect_workflow_context looks for the workflow_* folders, a
    materials.db and a .mace_context_* above the job's folder, so none may sit above this one."""
    p = Path(path).resolve()
    for a in [p, *p.parents]:
        hits = [n for n in WORKFLOW_FOLDER_NAMES if (a / n).exists()] + \
               [x.name for x in a.glob(".mace_context_*")]
        if hits:
            raise RuntimeError("%s holds %s: a workflow folder above the work folder would be found "
                               "by the engine" % (a, ", ".join(hits)))


def setup_env(base, next_id=None):
    """The child environment (the golden harness's fixed keys, item 5's fake SLURM and modules) with
    HOME, XDG_*, TMPDIR and the queue state beside, never inside, the workflow's folder `base/wf`."""
    zz = Path(base) / "zz"
    env = dict(_FIXED_ENV)
    for key, sub in _WORK_DIRS.items():
        (zz / sub).mkdir(parents=True, exist_ok=True)
        env[key] = str(zz / sub)
    (zz / "mplconfig").mkdir(exist_ok=True)
    env["MPLCONFIGDIR"] = str(zz / "mplconfig")
    env["MACE_FOLDER_SETTINGS"] = "none"
    state = {"assoc": ["grp_x", "grp_y"], "default_account": "grp_x", "partitions": PARTITIONS,
             "assoc_mgr": ASSOC_MGR}
    if next_id is not None:
        state["next_id"] = next_id
    fake = FakeSlurm(zz / "fs", state)
    fm = FakeModules(zz / "fm", {"CRYSTAL/23-foss-2023b": {"root": True}}, python=False)
    env["PATH"] = fake.env["PATH"]
    env["FAKE_SLURM_STATE"] = fake.env["FAKE_SLURM_STATE"]
    env["FAKE_SLURM_LOG"] = fake.env["FAKE_SLURM_LOG"]
    env["MACE_HOSTNAME"] = OTHER_HOST
    return fm.env(env), fake


def mace(repo, env, cwd, *argv, stdin="", timeout=600):
    return subprocess.run([sys.executable, str(Path(repo) / "mace_cli"), "--no-banner", *argv], env=env,
                          cwd=str(cwd), input=stdin, capture_output=True, text=True, timeout=timeout)


def db_rows(db):
    """The calculations table, read-only (never immutable=1: a WAL database)."""
    con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM calculations ORDER BY calc_id")]
    finally:
        con.close()


def standin(calc_type):
    """(the suite's .out for a step type of diamond, whether the step leaves a wavefunction)."""
    base = calc_type.rstrip("0123456789")
    low = base.lower()
    d = SUITE / base
    for name in ("diamond_%s.out.xz" % low, "diamond_%s.out" % low):
        if (d / name).is_file():
            return d / name, base in SCF_TYPES
    return None, base in SCF_TYPES


def script_exports(text):
    return dict(re.findall(r'^export (MACE_[A-Z_]+)="?([^"\n]*)"?\s*$', text, re.M))


def script_callback_argv(text, exports, repo):
    """The job script's own completion-callback command, with the install at `repo`."""
    var = "MACE_CONTEXT_DIR" if "MACE_CONTEXT_DIR" in exports else "MACE_DB_PATH"
    for m in re.finditer(r'^\s*python "\$QUEUE_MANAGER" (.*)$', text, re.M):
        args = shlex.split(m.group(1))
        if "--db-path" in args and "$" + var in args[args.index("--db-path") + 1]:
            args = [a.replace("$MACE_CONTEXT_DIR", exports.get("MACE_CONTEXT_DIR", ""))
                    .replace("$MACE_DB_PATH", exports.get("MACE_DB_PATH", "")) for a in args]
            return [sys.executable, str(Path(repo) / "mace" / "queue" / "manager.py"), *args]
    raise AssertionError("no completion-callback line for %s in the job script" % var)


def complete_row(env, fake, repo, row, timeout=600):
    """The job of `row` ends: its output appears, the job leaves the queue and its completion
    callback runs, with the job script's exports and command line (copied from
    tests/queue_budget_helpers.complete)."""
    work = Path(row["input_file"]).parent
    stem = Path(row["input_file"]).stem
    out, scf = standin(row["calc_type"])
    assert out is not None, "no stand-in output for %s" % row["calc_type"]
    data = lzma.open(out).read() if out.suffix == ".xz" else out.read_bytes()
    (work / (stem + ".out")).write_bytes(data)
    if scf:
        (work / (stem + ".f9")).write_bytes(STANDIN_F9)
    sh = work / (stem + ".sh")
    text = sh.read_text()
    exports = script_exports(text)
    fake.set_record(str(row["slurm_job_id"]), state="COMPLETED")
    cenv = dict(env, **exports)
    cenv.update(SLURM_JOB_ID=str(row["slurm_job_id"]), MACE_HOME=str(repo), PYTHONPATH=str(repo))
    p = subprocess.run(script_callback_argv(text, exports, repo), cwd=str(work), env=cenv,
                       capture_output=True, text=True, timeout=timeout)
    fake.remove_record(str(row["slurm_job_id"]))
    return p


def cksum_stamp(path):
    """Rewrite the trailing cksum marker of a job script (through /usr/bin/cksum, as the product does)."""
    lines = Path(path).read_bytes().splitlines(keepends=True)
    assert lines and lines[-1].decode().startswith(MARKER), path
    body = b"".join(lines[:-1])
    out = subprocess.run(["cksum"], input=body, capture_output=True, check=True).stdout.split()
    Path(path).write_bytes(body + ("%s%s %s\n" % (MARKER, out[0].decode(), out[1].decode())).encode())


def cksum_matches(path):
    lines = Path(path).read_bytes().splitlines(keepends=True)
    if not lines or not lines[-1].decode(errors="replace").startswith(MARKER):
        return None
    body = b"".join(lines[:-1])
    out = subprocess.run(["cksum"], input=body, capture_output=True, check=True).stdout.split()
    return lines[-1].decode().strip() == ("%s%s %s" % (MARKER, out[0].decode(), out[1].decode()))


def db_replace(db, pairs):
    """Apply replace(old, new) for every pair to every TEXT value of every table."""
    con = sqlite3.connect(str(db), isolation_level=None)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                            "AND name NOT LIKE 'sqlite_%'")]
        con.execute("BEGIN")
        for t in tables:
            for c in [r[1] for r in con.execute('PRAGMA table_info("%s")' % t)]:
                expr, params = '"%s"' % c, []
                for old, new in pairs:
                    expr = "replace(%s, ?, ?)" % expr
                    params += [old, new]
                con.execute('UPDATE "%s" SET "%s" = %s WHERE typeof("%s") = \'text\'' % (t, c, expr, c), params)
        con.execute("COMMIT")
        con.execute("PRAGMA journal_mode=DELETE")
        con.execute("VACUUM")
    finally:
        con.close()


def load_index():
    return json.loads(INDEX.read_text()) if INDEX.is_file() else {"fixtures": []}


def fixture_names():
    return [f["name"] for f in load_index()["fixtures"]]


def read_archive():
    """{member name: TarInfo} and the open archive bytes."""
    return ARCHIVE.read_bytes()


def open_tar(blob):
    return tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz")


def is_text(data):
    if b"\0" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


# ---------------------------------------------------------------- the test

@pytest.fixture(scope="module")
def archive_blob():
    return ARCHIVE.read_bytes()


def _unpack(blob, entry, base):
    """Extract one fixture into base/wf and replace the tokens; returns the context database path."""
    base = Path(base)
    wf = base / "wf"
    wf.mkdir()
    prefix = entry["name"] + "/"
    with open_tar(blob) as tar:
        members = []
        for m in tar.getmembers():
            if m.name.startswith(prefix):
                m.name = m.name[len(prefix):]
                members.append(m)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(str(wf), members=members, filter="data")
        else:                                                    # Python < 3.11.4
            tar.extractall(str(wf), members=members)
    tokens = {"@ROOT@": str(wf), "@MACE_HOME@": str(REPO_ROOT), "@HOME@": str(base / "zz" / "home"),
              "@PY@": sys.executable}
    scripts = []
    for mem in entry["members"]:
        p = wf / mem["path"]
        if mem["text"]:
            text = p.read_text()
            new = text
            for tok, val in tokens.items():
                new = new.replace(tok, val)
            if new != text:
                p.write_text(new)
            if mem["cksum_ok"]:
                scripts.append(p)
    for p in scripts:
        cksum_stamp(p)
    db = wf / entry["plan_dir"] / (".mace_context_%s" % entry["workflow_id"]) / "materials.db"
    db_replace(db, [(tok, val) for tok, val in tokens.items()])
    return db


def test_archive_matches_index(archive_blob):
    """INDEX.json is rebuilt from the archive: the same members, sizes and hashes, in order."""
    idx = load_index()
    assert len(idx["fixtures"]) == 26
    seen = {}
    with open_tar(archive_blob) as tar:
        names = [m.name for m in tar.getmembers()]
        assert names == sorted(names), "archive members are sorted"
        for m in tar.getmembers():
            assert (m.mtime, m.uid, m.gid, m.uname, m.gname) == (0, 0, 0, "", ""), m.name
            assert m.mode in (0o644, 0o755), (m.name, oct(m.mode))
            if m.isfile():
                data = tar.extractfile(m).read()
                fx, rel = m.name.split("/", 1)
                seen.setdefault(fx, {})[rel] = (hashlib.sha256(data).hexdigest(), len(data), is_text(data))
    assert sorted(seen) == [f["name"] for f in idx["fixtures"]] == sorted(f["name"] for f in idx["fixtures"])
    for f in idx["fixtures"]:
        listed = {m["path"]: (m["sha256"], m["size"], m["text"]) for m in f["members"]}
        assert listed == seen[f["name"]], f["name"]


def test_fixture_set_is_the_documented_one():
    names = fixture_names()
    want = ["%s-%s-launched" % (t, s) for t in TEMPLATES for s in STARTS] + \
           ["%s-d12-advanced" % t for t in TEMPLATES if t != "basic_opt"]
    assert sorted(names) == sorted(want)
    assert len(load_index()["fixtures"]) == 26


@pytest.mark.parametrize("name", fixture_names())
def test_1_1_6_folder_is_resumed(name, isolated_dir, archive_blob, monkeypatch):
    ancestor_guard(isolated_dir)
    entry = next(f for f in load_index()["fixtures"] if f["name"] == name)
    db = _unpack(archive_blob, entry, isolated_dir)
    wid, plan_dir = entry["workflow_id"], isolated_dir / "wf" / entry["plan_dir"]
    start, state, template = entry["start"], entry["state"], entry["template"]
    env, fake = setup_env(isolated_dir, next_id=entry["slurm_next_id"])
    for r in db_rows(db):
        if r["status"] == "submitted" and r["slurm_job_id"]:
            fake.add_record(id=str(r["slurm_job_id"]), state="RUNNING", user="tester",
                            name=Path(r["input_file"]).stem, workdir=r["work_dir"],
                            command=str(Path(r["input_file"]).with_suffix(".sh")))

    own(env, plan_dir)

    # 1. --status reads the 1.1.6 folder
    def status():
        p = mace(REPO_ROOT, env, plan_dir, "workflow", "--status", wid, "--json")
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        return json.loads(p.stdout)

    def check_nodes(doc):
        assert doc["workflow_id"] == wid
        assert doc["sequence"] == entry["sequence"]
        rows = db_rows(db)
        (mat,) = doc["materials"]
        assert [n["calc_type"] for n in mat["nodes"]] == entry["sequence"]
        for i, node in enumerate(mat["nodes"]):
            mine = [r for r in rows if r["calc_type"] == node["calc_type"]]
            if not mine:
                assert node["state"] == "planned", node
            elif any(r["status"] == "completed" for r in mine):
                assert node["state"] == "completed", node
            else:
                assert node["state"] in ("queued", "running"), node
                assert node["db_status"] == "submitted"
    check_nodes(status())

    # 4. the re-validation path (before the callbacks, so the files are still 1.1.6's)
    _revalidate(isolated_dir, plan_dir, entry, env, monkeypatch)

    # 2. one callback per submitted row that has a stand-in
    before = {r["calc_id"] for r in db_rows(db)}
    todo = [r for r in db_rows(db) if r["status"] == "submitted" and standin(r["calc_type"])[0] is not None]
    assert todo, "nothing submitted in %s" % name
    order = {t: i for i, t in enumerate(entry["sequence"])}
    todo.sort(key=lambda r: (order.get(r["calc_type"], 99), r["calc_type"], r["input_file"]))
    for r in todo:
        p = complete_row(env, fake, REPO_ROOT, r)
        out = p.stdout + p.stderr
        assert p.returncode == 0, out[-3000:]
        assert not BAD_OUTPUT.search(out), out[-3000:]
    rows = db_rows(db)
    done = {r["calc_id"]: r for r in rows}
    for r in todo:
        got = done[r["calc_id"]]
        assert got["status"] == "completed", (r["calc_type"], got["status"])
        assert json.loads(got["settings_json"] or "{}").get("workflow_processed") or \
            got.get("workflow_processed"), (r["calc_type"], "workflow_processed not set")
    new = [r for r in rows if r["calc_id"] not in before]
    key = "%s|%s|%s" % (template, start, state)
    assert sorted(r["calc_type"] for r in new) == EXPECTED.get(key, "UNSET"), \
        "%s: %s" % (key, sorted(r["calc_type"] for r in new))
    sequence = entry["sequence"]
    sbatch = fake.calls("sbatch")
    for r in new:
        ct = r["calc_type"]
        added = json.loads(r["settings_json"] or "{}").get("inserted_for")     # a DOSS added for a TRANSPORT
        assert ct in sequence or (ct == "DOSS" and added in sequence), (ct, sequence)
        inp = Path(r["input_file"])
        want = ".d3" if ct in D3_TYPES else ".d12"
        assert inp.suffix == want, (ct, inp)
        folder = isolated_dir / "wf" / entry["plan_dir"] / "workflow_outputs" / wid
        if added:
            assert re.fullmatch(r"step_\d{3}_DOSS", inp.relative_to(folder).parts[0]), (ct, inp)
        else:
            pos = sequence.index(ct) + 1
            assert inp.relative_to(folder).parts[0] == "step_%03d_%s" % (pos, ct), (ct, inp)
        sh = inp.with_suffix(".sh")
        assert sh.is_file(), sh
        calls = [c for c in sbatch if (Path(c["cwd"]) / c["argv"][-1]).resolve() == sh.resolve()]
        assert len(calls) == 1 and Path(calls[0]["cwd"]) == sh.parent, (ct, calls)
        assert r["status"] == "submitted"
    if template == "basic_opt" or (template == "opt_sp" and state == "advanced"):
        assert not new

    # 3. --status again
    doc = status()
    assert doc["workflow_id"] == wid
    (mat,) = doc["materials"]
    states = {n["calc_type"]: n["state"] for n in mat["nodes"]}
    for r in new:
        assert states[r["calc_type"]] in ("queued", "running"), states


def _revalidate(isolated_dir, plan_dir, entry, env, monkeypatch):
    """C5: the GUI's clone reads the 1.1.6 spec copy without validating; the builder's check_spec
    then runs `mace workflow --spec` in check mode; and the CLI re-reads the spec copy itself."""
    from mace.gui import workflow_actions, workflow_build
    wid = entry["workflow_id"]
    root = (isolated_dir / "wf").resolve()
    folder = plan_dir.resolve()
    plan = workflow_actions.wf_status.load_plan(folder, wid)
    info = workflow_actions.clone(root, folder, wid, plan)
    assert info["available"] is True, info
    draft = info["draft"]
    assert list(draft["sequence"]) == entry["sequence"] == list(plan["workflow_sequence"])
    files = [root / t for t in info["targets"]]
    inp = workflow_build.Inputs(info["kind"], files[0].parent, files, [f.stem for f in files])
    monkeypatch.setattr(workflow_build, "cli_env", lambda: dict(env))
    chk = isolated_dir / "chk"
    chk.mkdir()
    res = workflow_build.check_spec(root, inp, draft, chk)
    assert res["ok"] is True and res["sequence"] == entry["sequence"], res
    spec = folder / "workflow_configs" / ("spec_%s" % wid[len("workflow_"):]) / "spec.json"
    p = mace(REPO_ROOT, env, isolated_dir, "workflow", "--spec", str(spec), "--json")
    doc = json.loads(p.stdout)
    if p.returncode != 0:
        # Known defect of 1.1.6 itself (recorded in the handoff, not fixed here): its spec copy holds both
        # `template` and `sequence`, and `null` execution values, which `--spec` refuses; 1.1.6 refuses its
        # own copy the same way.
        assert (p.returncode, doc) == (2, {"ok": False, "error": "give template or sequence, not both"}), doc
    else:
        assert doc["ok"] is True and doc["sequence"] == entry["sequence"], doc
    # the same copy without `template` and the null execution values: every step still passes
    raw = json.loads(spec.read_text())
    raw.pop("template", None)
    raw["execution"] = {k: v for k, v in raw["execution"].items() if v is not None}
    again = isolated_dir / "spec_copy_sequence.json"
    again.write_text(json.dumps(raw))
    p = mace(REPO_ROOT, env, isolated_dir, "workflow", "--spec", str(again), "--json")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    doc = json.loads(p.stdout)
    assert doc["ok"] is True and doc["sequence"] == entry["sequence"], doc


# ---------------------------------------------------------------- spec fixtures

def spec_names():
    f = SPECS / "expected.json"
    return sorted(json.loads(f.read_text())) if f.is_file() else []


@pytest.mark.parametrize("name", spec_names())
def test_1_1_6_spec_is_still_accepted(name, isolated_dir):
    ancestor_guard(isolated_dir)
    expected = json.loads((SPECS / "expected.json").read_text())[name]
    work = isolated_dir / "wf"
    (work / "in").mkdir(parents=True)
    ext = "cif" if json.loads((SPECS / (name + ".json")).read_text())["inputs"]["type"] == "cif" else "d12"
    shutil.copyfile(SUITE / "OPT" / ("diamond_opt." + ext), work / "in" / ("diamond_opt." + ext))
    for f in SPECS.glob(name + ".*.json"):
        shutil.copyfile(f, work / f.name)
    shutil.copyfile(SPECS / (name + ".json"), work / "spec.json")
    env, _ = setup_env(isolated_dir)
    p = mace(REPO_ROOT, env, work, "workflow", "--spec", "spec.json", "--json")
    assert p.returncode == expected["rc"], p.stdout[-2000:] + p.stderr[-2000:]
    doc = json.loads(p.stdout)
    assert doc["sequence"] == expected["sequence"]
    assert sorted(doc["steps"]) == sorted(expected["steps"])
    for key, want in expected["steps"].items():
        got = doc["steps"][key]
        assert got["calc_type"] == want["calc_type"], key
        assert got["settings_origin"] == want["settings_origin"], key
        assert set(want["settings_keys"]) <= set(got["settings"]), key
        assert pick_step(want["calc_type"], want["set"], got["settings"]) == want["set"], key


# ---------------------------------------------------------------- generator (never run by pytest)

BAND_CFG = {"version": "1.0", "type": "d3_configuration", "calculation_type": "BAND",
            "configuration": {"n_points": 500}}
FREQ_CFG = {"calculation_type": "FREQ"}
CIF_CFG = {"calculation_type": "OPT", "dft_functional": "PBE0"}
D12 = {"type": "d12", "files": ["in/diamond_opt.d12"]}
CIF = {"type": "cif", "files": ["in/diamond_opt.cif"]}
# name -> (spec, {settings file suffix: content}); a settings file is stored as specs/<name>.<suffix>.json
# and the spec names it `<name>.<suffix>.json`. Between them they hold every STEP_KEYS key except `code`
# (tests/test_p8e_seams.py covers it): settings_file, overrides, resources, note; an override of each OVERRIDE_KEYS kind, relaxation_time
# auto (the TAU insertion), execution keys and a label.
SPEC_FIXTURES = {
    "resources_note_execution": ({
        "version": 1, "label": "run-116", "inputs": D12, "template": "complete",
        "steps": {"OPT_1": {"resources": {"ntasks": 16, "partition": "short"}, "note": "first step"},
                  "BAND_3": {"resources": {"memory": "48G", "exclude": "node-[1-2]"}, "note": "bands"},
                  "FREQ_5": {"resources": {"walltime": "5-00:00:00", "memory_per_cpu": "6G"}}},
        "execution": {"walltime": "4:00:00", "max_jobs": 50, "auto_progression": True,
                      "job_arrays": {"first_step": True, "max_running": 5}},
        "description": "every step key and execution key"}, {}),
    "settings_files": ({
        "version": 1, "inputs": D12, "template": "complete",
        "steps": {"BAND_3": {"settings_file": "settings_files.BAND_3.json", "note": "n_points"},
                  "FREQ_5": {"settings_file": "settings_files.FREQ_5.json"}}},
        {"BAND_3": BAND_CFG, "FREQ_5": FREQ_CFG}),
    "sp_soc": ({
        "version": 1, "inputs": D12, "sequence": ["OPT", "SP", "BAND"],
        "steps": {"SP_2": {"overrides": {"soc": True, "soc_ecp": "stutsc",
                                         "soc_basis": "pob-tzvp-rev2-soc", "smear": 0.005}}}}, {}),
    "sp_method_tolerance": ({
        "version": 1, "inputs": D12, "template": "opt_sp_freq",
        "steps": {"SP_2": {"overrides": {"method_modifications": {"new_functional": "HSE06"},
                                         "tolerance_modifications": {"custom_tolerances": {"TOLINTEG": "8 8 8 8 16"}}}}}}, {}),
    "freq_settings": ({
        "version": 1, "inputs": D12, "template": "opt_sp_freq",
        "steps": {"FREQ_3": {"overrides": {"frequency_settings": {"mode": "GAMMA"},
                                           "method_modifications": {"new_functional": "PBE0",
                                                                    "use_dispersion": False}}}}}, {}),
    "double_opt_override": ({
        "version": 1, "label": "dbl-opt", "inputs": D12, "template": "double_opt",
        "steps": {"OPT2_2": {"overrides": {"optimization_type": "FULLOPTG",
                                           "scf_modifications": {"MAXCYCLE": 200}}}}}, {}),
    "d3_overrides": ({
        "version": 1, "inputs": D12, "template": "full_electronic",
        "steps": {"BAND_3": {"overrides": {"d3_config": {"n_points": 300}}},
                  "DOSS_4": {"overrides": {"d3_settings": {"n_points": 400}}}}}, {}),
    "tau_auto": ({
        "version": 1, "inputs": D12, "sequence": ["OPT", "SP", "TRANSPORT"],
        "steps": {"TRANSPORT_3": {"overrides": {"relaxation_time": "auto"}}}}, {}),
    "tau_options": ({
        "version": 1, "inputs": D12, "sequence": ["OPT", "SP", "TAU", "TRANSPORT"],
        "steps": {"TAU_3": {"overrides": {"carrier": "electron", "strict": True, "fallback_fs": 12.0}},
                  "TRANSPORT_4": {"overrides": {"relaxation_time": "auto"}}}}, {}),
    "module_elastic_settings": ({
        "version": 1, "inputs": D12, "sequence": ["OPT", "SP", "ELASTIC"],
        "steps": {"ELASTIC_3": {"overrides": {"elastic_settings": {"mode": "ELAPIEZO", "numderiv": 5}}}}}, {}),
    "cif_start": ({
        "version": 1, "inputs": CIF, "sequence": ["OPT", "SP"],
        "steps": {"OPT_1": {"settings_file": "cif_start.OPT_1.json",
                            "overrides": {"basis_set": "DEF2-TZVP"}}}},
        {"OPT_1": CIF_CFG}),
    "custom_numbered": ({
        "version": 1, "inputs": D12, "sequence": ["OPT", "SP", "SP2", "FREQ"],
        "steps": {"SP2_3": {"overrides": {"soc": False}}}}, {}),
}


def pick(want, got):
    """`got` restricted to the structure of `want`: a dict by its keys, recursively; else `got` itself."""
    if isinstance(want, dict):
        return {k: pick(v, got.get(k) if isinstance(got, dict) else None) for k, v in want.items()}
    return got


def pick_step(calc_type, want, settings):
    """The values a step resolved to for the override keys `want` names (a TAU step's are its `tau` block)."""
    return pick(want, settings.get("tau") if calc_type == "TAU" else settings)


def _spec_overrides(spec):
    """{calc type: the overrides the spec gives that step}, keyed by type (a TAU insertion renumbers
    the steps after it, so `TRANSPORT_3` is `TRANSPORT_4` in the resolved steps)."""
    return {key.rsplit("_", 1)[0]: dict(step.get("overrides") or {})
            for key, step in (spec.get("steps") or {}).items()}


def regen_specs(mace116, work, py):
    SPECS.mkdir(parents=True, exist_ok=True)
    for old in SPECS.glob("*.json"):
        old.unlink()
    expected = {}
    for name, (spec, files) in SPEC_FIXTURES.items():
        base = Path(work) / ("spec-" + name)
        shutil.rmtree(base, ignore_errors=True)
        (base / "in").mkdir(parents=True)
        ext = "cif" if spec["inputs"]["type"] == "cif" else "d12"
        shutil.copyfile(SUITE / "OPT" / ("diamond_opt." + ext), base / "in" / ("diamond_opt." + ext))
        for suffix, cfg in files.items():
            (base / ("%s.%s.json" % (name, suffix))).write_text(json.dumps(cfg, indent=2) + "\n")
        (base / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
        env, _ = setup_env(base)
        p = mace(mace116, env, base, "workflow", "--spec", "spec.json", "--json")
        if p.returncode != 0:
            raise SystemExit("1.1.6 refuses spec %s (not a fixture): %s" % (name, (p.stdout + p.stderr)[-800:]))
        doc = json.loads(p.stdout)
        steps = {}
        for key, st in doc["steps"].items():
            want = _spec_overrides(spec).get(st["calc_type"], {})
            ov = pick_step(st["calc_type"], want, st["settings"])
            steps[key] = {"calc_type": st["calc_type"], "settings_origin": st["settings_origin"],
                          "settings_keys": sorted(st["settings"]), "set": ov}
        expected[name] = {"rc": p.returncode, "sequence": doc["sequence"], "steps": steps}
        (SPECS / (name + ".json")).write_text(json.dumps(spec, indent=2) + "\n")
        for suffix, cfg in files.items():
            (SPECS / ("%s.%s.json" % (name, suffix))).write_text(json.dumps(cfg, indent=2) + "\n")
    (SPECS / "expected.json").write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
    return expected


def gen_fixture(mace116, work, template, start, state, py):
    """One workflow at v1.1.6: plan, launch, and (advanced) the OPT completed by 1.1.6's own callback."""
    base = Path(work) / ("%s-%s-%s" % (template, start, state))
    shutil.rmtree(base, ignore_errors=True)
    wf = base / "wf"
    (wf / "in").mkdir(parents=True)
    src = SUITE / "OPT" / ("diamond_opt." + start)
    shutil.copyfile(src, wf / "in" / src.name)
    (wf / "spec.json").write_text(json.dumps(
        {"version": 1, "inputs": {"type": start, "files": ["in/" + src.name]}, "template": template}))
    env, fake = setup_env(base)
    p = mace(mace116, env, wf, "workflow", "--spec", "spec.json", "--write-plan", "--json")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    doc = json.loads(p.stdout)
    wid = doc["workflow_id"]
    p = mace(mace116, env, wf, *[str(a) for a in doc["launch"][1:]], stdin="y\n" * 20)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    plans = list(wf.glob("**/workflow_configs/workflow_plan_%s.json" % wid[len("workflow_"):]))
    assert len(plans) == 1, plans
    plan_dir = plans[0].parent.parent
    db = plan_dir / (".mace_context_%s" % wid) / "materials.db"
    if state == "advanced":
        todo = [r for r in db_rows(db) if r["status"] == "submitted"]
        assert [r["calc_type"] for r in todo] == ["OPT"], todo
        for r in todo:
            q = complete_row(env, fake, mace116, r)
            assert q.returncode == 0 and not BAD_OUTPUT.search(q.stdout + q.stderr), q.stdout[-2000:]
        assert [r["calc_type"] for r in db_rows(db) if r["status"] == "submitted"], "OPT gave no next step"
    return base, wid, plan_dir, db


def _tokens(base, mace116, py):
    base = Path(base)
    pairs = [(str(base / "zz" / "home"), "@HOME@"), (str(base / "wf"), "@ROOT@"),
             (str(Path(mace116)), "@MACE_HOME@"), (py, "@PY@")]
    for real, tok in list(pairs):
        r = str(Path(real).resolve())
        if r != real and tok != "@PY@":
            pairs.append((r, tok))
    return sorted(pairs, key=lambda kv: -len(kv[0]))


def pack_fixture(base, name, wid, plan_dir, db, mace116, py, template, start, state):
    base = Path(base)
    wf = base / "wf"
    pairs = _tokens(base, mace116, py)
    # the context database: checkpoint, replace the paths in every text value, vacuum
    db_replace(db, pairs)
    raw = db.read_bytes()
    for old, _ in pairs:
        assert old.encode() not in raw, "%s left in the database" % old
    con = sqlite3.connect(str(db))
    rows = [(r[0], r[1]) for r in con.execute("SELECT calc_type, status FROM calculations ORDER BY calc_id")]
    tables = sorted(r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'"))
    user_version = con.execute("PRAGMA user_version").fetchone()[0]
    ids = [r[0] for r in con.execute("SELECT slurm_job_id FROM calculations WHERE slurm_job_id IS NOT NULL")]
    con.close()
    for extra in db.parent.glob("materials.db-*"):
        extra.unlink()
    seq = json.loads(next(wf.glob("**/workflow_configs/workflow_plan_*.json")).read_text())["workflow_sequence"]
    members, dirs, blobs = [], [], {}
    for p in sorted(wf.rglob("*")):
        rel = p.relative_to(wf).as_posix()
        if p.is_dir():
            dirs.append(rel)
            continue
        data = p.read_bytes()
        text = is_text(data)
        ok = cksum_matches(p) if text and data.splitlines()[-1:] and \
            data.splitlines()[-1].decode().startswith(MARKER) else None
        if text and p != db:
            s = data.decode()
            for old, tok in pairs:
                s = s.replace(old, tok)
            data = s.encode()
        mode = 0o755 if (p.stat().st_mode & 0o111) else 0o644
        blobs[rel] = (data, mode)
        members.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data),
                        "text": text and p != db, "cksum_ok": ok})
    for m in members:
        data, _ = blobs[m["path"]]
        for w in LEAK_WORDS:
            if w.encode() in data:
                raise SystemExit("%s/%s holds %r after the substitution: stop and report" % (name, m["path"], w))
    entry = {"name": name, "template": template, "start": start, "state": state, "workflow_id": wid,
             "plan_dir": plan_dir.relative_to(wf).as_posix(), "sequence": seq,
             "slurm_next_id": 1 + max(int(i) for i in ids), "user_version": user_version, "tables": tables,
             "rows": rows, "dirs": dirs, "members": members}
    return entry, blobs, dirs


def write_archive(packed):
    """fixtures.tar.xz: PAX, sorted members, mtime 0, uid/gid 0, no names, fixed modes, xz preset 9."""
    items = []
    for entry, blobs, dirs in packed:
        n = entry["name"]
        for d in dirs:
            items.append(("%s/%s" % (n, d), None, 0o755))
        for rel, (data, mode) in blobs.items():
            items.append(("%s/%s" % (n, rel), data, mode))
    items.sort(key=lambda t: t[0])
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data, mode in items:
            ti = tarfile.TarInfo(name)
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname, ti.mode = 0, 0, 0, "", "", mode
            if data is None:
                ti.type = tarfile.DIRTYPE
                tar.addfile(ti)
            else:
                ti.size = len(data)
                tar.addfile(ti, io.BytesIO(data))
    ARCHIVE.write_bytes(lzma.compress(raw.getvalue(), format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=9))


def regen(mace116, work, only=None, specs_only=False):
    import datetime
    mace116, work = Path(mace116).resolve(), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    ancestor_guard(work)
    py = sys.executable
    DATA.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", str(mace116), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    regen_specs(mace116, work, py)
    if specs_only:
        return
    packed = []
    names = [(t, s, "launched") for t in TEMPLATES for s in STARTS] + \
            [(t, "d12", "advanced") for t in TEMPLATES if t != "basic_opt"]
    for t, s, st in names:
        name = "%s-%s-%s" % (t, s, st)
        if only and name not in only:
            continue
        print("generating", name, flush=True)
        base, wid, plan_dir, db = gen_fixture(mace116, work, t, s, st, py)
        packed.append(pack_fixture(base, name, wid, plan_dir, db, mace116, py, t, s, st))
    packed.sort(key=lambda x: x[0]["name"])
    write_archive(packed)
    header = {"tag": "v1.1.6", "tag_sha": sha,
              "generator": "python tests/test_workflow_116_resume.py --regen --mace-116 <worktree at v1.1.6> "
                           "--work <folder>",
              "python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
              "date": datetime.date.today().isoformat(),
              "tokens": ["@ROOT@", "@HOME@", "@MACE_HOME@", "@PY@"]}
    INDEX.write_text(json.dumps({"header": header, "fixtures": [e for e, _, _ in packed]}, indent=1) + "\n")
    print("archive bytes:", ARCHIVE.stat().st_size)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regen", action="store_true", required=True)
    ap.add_argument("--mace-116", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", default="", help="comma-separated fixture names (a partial archive, for trials)")
    ap.add_argument("--specs-only", action="store_true")
    a = ap.parse_args()
    regen(a.mace_116, a.work, [x for x in a.only.split(",") if x], a.specs_only)
